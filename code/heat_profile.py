"""Certified truncation and sampling-unit-aware spherical heat profiles.

Convention: unit S^2, normalized area, generator Delta, K_t = k_(2t).
Certificates cover the analytic series tail and the production Chebyshev
recurrence under documented IEEE binary64 assumptions. The operational paired
confidence calculation uses Decimal90 reductions and outward-rounded endpoints.
Full U-statistic point summaries use conventional floating reductions.
For user-supplied inferential data, use inference.paired_inference to validate
independent-unit identifiers, weights, and the prespecified scale grid.
"""
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from functools import lru_cache
import math
import numpy as np
from scipy.special import eval_legendre


def _float_upper(value):
    """Round a nonnegative Decimal upper bound outward to binary64."""
    result = float(value)
    if math.isfinite(result) and Decimal.from_float(result) < value:
        result = math.nextafter(result, math.inf)
    return result


@lru_cache(maxsize=4096, typed=True)
def tail_bound(t, degree):
    """Conservative integral tail for the exact supplied binary64 time.

    Check the decreasing-summand condition with integer arithmetic. Decimal.exp
    is correctly rounded to nearest even (independently of the context's
    rounding mode), so advance its result by one Decimal ulp before dividing.
    Directed intermediate arithmetic and the final conversion also cover
    underflow: a positive tail is never returned as binary64 zero.
    """
    t = float(t)
    if not math.isfinite(t) or t <= 0:
        raise ValueError('finite positive time required')
    if isinstance(degree, (bool, np.bool_)) or not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError('nonnegative integer degree required')
    degree = int(degree)
    numerator, denominator = t.as_integer_ratio()
    if numerator * (2*degree+1)**2 < denominator:
        return math.inf
    with localcontext() as ctx:
        ctx.prec = 80
        td = Decimal.from_float(t)
        ctx.rounding = ROUND_CEILING
        exponent_upper = -Decimal(2*degree*(degree+1)) * td
        exponential_upper = exponent_upper.exp().next_plus()
        ctx.rounding = ROUND_FLOOR
        divisor_lower = Decimal(2) * td
        ctx.rounding = ROUND_CEILING
        return _float_upper(exponential_upper / divisor_lower)


def cutoff(t, tol=1e-10):
    t, tol = float(t), float(tol)
    if not (math.isfinite(t) and t>0 and 0<tol<1):
        raise ValueError('positive time and tolerance in (0,1) required')
    numerator, denominator = t.as_integer_ratio()
    threshold = (denominator + numerator - 1) // numerator
    root = math.isqrt(threshold)
    root += root*root < threshold
    first = max(1, root//2)
    if tail_bound(t, first) <= tol:
        return first
    # Bracketing avoids an unbounded linear walk at extremely small times.
    lower, upper = first, 2*first
    while tail_bound(t, upper) > tol:
        lower, upper = upper, 2*upper
    while upper-lower > 1:
        middle = (lower+upper)//2
        if tail_bound(t, middle) <= tol:
            upper = middle
        else:
            lower = middle
    return upper


def time_grid(angles):
    angles=np.asarray(angles,float)
    if np.any(~np.isfinite(angles)) or np.any(angles<=0):
        raise ValueError('positive finite angular parameters required')
    return np.deg2rad(angles)**2/8


def validate(X,w=None,unit_ids=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]!=3 or len(X)==0 or np.any(~np.isfinite(X)):
        raise ValueError('finite nonempty n-by-3 coordinates required')
    if np.max(np.abs(np.linalg.norm(X,axis=1)-1))>1e-10:
        raise ValueError('coordinates must lie on the unit sphere')
    w=np.full(len(X),1/len(X)) if w is None else np.asarray(w,float)
    if w.shape!=(len(X),) or np.any(~np.isfinite(w)) or np.any(w<0):
        raise ValueError('finite nonnegative weights required')
    if abs(w.sum()-1)>1e-12:
        raise ValueError('weights must sum to one; normalize explicitly')
    ids=None if unit_ids is None else np.asarray(unit_ids)
    if ids is not None and ids.shape!=(len(X),):
        raise ValueError('one independent-unit identifier per label required')
    keep=w>0
    return X[keep],w[keep],None if ids is None else ids[keep]


def independent_units(X,w,ids,deterministic_weights=False):
    if ids is None or not deterministic_weights:
        raise ValueError('inference requires unit identifiers and observation-independent weights')
    keys,inv=np.unique(ids,return_inverse=True)
    pts=[]; weights=[]
    for k in range(len(keys)):
        at=np.flatnonzero(inv==k)
        if np.max(np.abs(X[at]-X[at[0]]))>1e-12:
            raise ValueError('split labels of one sampling unit must have identical coordinates')
        pts.append(X[at[0]]); weights.append(w[at].sum())
    weights=np.asarray(weights)
    if 1-np.dot(weights,weights)<=1e-14:
        raise ValueError('off-diagonal inference is undefined for one positive independent unit')
    return np.asarray(pts),weights


def _legendre_pair_kernels_check(X,times,tol=1e-10):
    """Complete-eigenspace recurrence. No clipping of kernel entries or energies."""
    times=np.atleast_1d(times); L=cutoff(float(times.min()),tol)
    C=X@X.T
    # Dot products rounded outside [-1,1] are restored to their geometric range.
    if np.max(np.abs(C))>1+1e-10:
        raise ValueError('invalid inner products')
    C=np.clip(C,-1,1)
    ell=np.arange(L+1)
    coefs=np.exp(-2*times[:,None]*ell*(ell+1))*(2*ell+1)
    K=np.broadcast_to(coefs[:,0,None,None],(len(times),len(X),len(X))).copy()
    p0=np.ones_like(C);p1=C
    K+=coefs[:,1,None,None]*p1
    for l in range(2,L+1):
        p=((2*l-1)*C*p1-(l-1)*p0)/l
        K+=coefs[:,l,None,None]*p
        p0,p1=p1,p
    diag=coefs.sum(axis=1)
    for j in range(len(times)):
        np.fill_diagonal(K[j],diag[j])
    err=np.array([tail_bound(float(t),L) for t in times])
    if np.min(K)<-max(err.max(),1e-10):
        raise FloatingPointError('material heat-kernel positivity violation')
    return K,diag,err,L


def spectral_energies(X,w,L):
    C=np.clip(X@X.T,-1,1); W=np.outer(w,w)
    B=np.empty(L+1);B[0]=np.sum(W)
    if L:
        B[1]=3*np.sum(W*C)
    p0=np.ones_like(C);p1=C
    for l in range(2,L+1):
        p=((2*l-1)*C*p1-(l-1)*p0)/l
        B[l]=(2*l+1)*np.sum(W*p)
        p0,p1=p1,p
    return B


def profile(X,times,w=None,unit_ids=None,deterministic_weights=False,tol=1e-10):
    X,w,ids=validate(X,w,unit_ids)
    K,c,err,L=pair_kernels(X,times,tol)
    raw=np.einsum('i,kij,j->k',w,K,w)
    ans={'raw':raw,'descriptive_number':c/raw,'c':c,'error':err,'degree':L,'labels':len(X)}
    if ids is not None:
        U,uw=independent_units(X,w,ids,deterministic_weights)
        UK,_,_,_=pair_kernels(U,times,tol)
        S=uw@uw;q=1-S
        off=np.einsum('i,kij,j->k',uw,UK,uw)-S*c
        ans.update(off=off/q,units=len(U),unit_weights=uw,S=S)
    return ans


def bd_radius(weights,c,delta,K):
    S=np.dot(weights,weights);q=1-S
    H=np.sum(weights**2*(1-weights)**2)
    return c/q*np.sqrt(2*H*np.log(2*K/delta))


def intervals(center,radius,c,error,log_tolerance=np.log(1.5)):
    """Numerator/denominator envelopes and conservative failure handling."""
    lower=np.maximum(1,center-radius-error)
    upper=np.minimum(c+error,center+radius+error)
    failure=lower>upper
    lower=np.where(failure,1,lower); upper=np.where(failure,c+error,upper)
    nlower=np.maximum(c-error,1)/upper
    nupper=(c+error)/lower
    selected=(np.log(nupper/nlower)<=2*log_tolerance)&~failure
    return {'lower':lower,'upper':upper,'N_lower':nlower,'N_upper':nupper,
            'N_report':np.sqrt(nlower*nupper),'selected':selected,'failure':failure}


def sample_vmf(n,kappa,rng,axis=2):
    u=rng.random(n)
    z=2*u-1 if kappa==0 else 1+np.log(u+(1-u)*np.exp(-2*kappa))/kappa
    phi=rng.uniform(0,2*np.pi,n)
    r=np.sqrt(1-z*z)
    X=np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
    if axis!=2:
        X[:,[axis,2]]=X[:,[2,axis]]
    return X


def sample_law(law,n,rng):
    kap={'uniform':0,'near_uniform':0.3,'vmf':4,'mixture':4,'concentrated':12}[law]
    X=sample_vmf(n,kap,rng)
    if law=='mixture':
        # Bernoulli component allocation is independent for every observation.
        signs=2*rng.integers(0,2,n)-1
        X*=signs[:,None]
    return X


def vmf_moments(kappa,L):
    """Legendre moments by a positive convergent spherical-Bessel series.

    Each inner series has a geometric tail bound below 1e-45. Decimal precision
    70 leaves >50 digits margin for the double precision output. Analytic heat
    tails dominate this arithmetic margin in all reported references.
    """
    if kappa==0:
        out=np.zeros(L+1);out[0]=1;return out
    with localcontext() as ctx:
        ctx.prec=70
        k=Decimal(str(kappa)); vals=[]
        for l in range(L+1):
            df=math.prod(range(1,2*l+2,2))
            term=k**l/Decimal(df);s=term;r=0
            while True:
                ratio=k*k/(2*Decimal(r+1)*Decimal(2*l+2*r+3))
                nxt=term*ratio
                if ratio<1 and nxt/(1-ratio)<Decimal('1e-45'):
                    break
                s+=nxt;term=nxt;r+=1
            vals.append(s)
        return np.array([float(x/vals[0]) for x in vals])


def law_moments(law,L):
    kappa={'uniform':0,'near_uniform':0.3,'vmf':4,'mixture':4,'concentrated':12}[law]
    b=vmf_moments(kappa,L)
    if law=='mixture':b[1::2]=0
    return b


def reference(law,times,tol=1e-12):
    L=cutoff(float(np.min(times)),tol)
    ell=np.arange(L+1);b=law_moments(law,L)
    A=np.exp(-2*np.asarray(times)[:,None]*ell*(ell+1))@((2*ell+1)*b*b)
    return A,np.array([tail_bound(float(t),L)+1e-13 for t in times])


def target_embedding(X,law,times,tol=1e-12,axis=2):
    L=cutoff(float(np.min(times)),tol);ell=np.arange(L+1)
    b=law_moments(law,L)
    P=np.array([eval_legendre(l,X[:,axis]) for l in ell])
    return (np.exp(-2*np.asarray(times)[:,None]*ell*(ell+1))*((2*ell+1)*b))@P


def paired_band(K,c,error,delta=.05,log_tolerance=np.log(1.5)):
    """Low-level band for a prevalidated equal-weight iid-unit kernel matrix.

    The caller is responsible for unit aggregation and a prespecified ordering.
    Use inference.paired_inference for the validated public entry point.
    """
    n=K.shape[-1];M=n//2
    if M<2:raise ValueError('paired confidence requires at least four independent units')
    Y=K[:,np.arange(0,2*M,2),np.arange(1,2*M,2)]
    return paired_values_band(Y,c,error,delta,log_tolerance)


def paired_values_band(Y,c,error,delta=.05,log_tolerance=np.log(1.5)):
    """High-precision scalar reductions and outward-rounded reported bounds.

    Decimal90 mean, sample variance, log and square root avoid treating binary64
    reductions as exact. For the bounded domain checked below, 1e-40 dominates
    all Decimal arithmetic error. Final binary conversions are outward rounded.
    This low-level routine assumes independent disjoint-pair values, valid
    numerical envelopes, and a prespecified grid; it does not validate ancestry.
    """
    M=Y.shape[1];K=Y.shape[0]
    if M<2 or M>10**6 or K>1000 or np.max(c)>10**12 or not 1e-12<=delta<1:
        raise ValueError('paired certificate domain: 2<=pairs<=1e6, K<=1000, c<=1e12, delta>=1e-12')
    ans={k:[] for k in ['lower','upper','N_lower','N_upper','N_report','selected','failure','center','radius']}
    with localcontext() as ctx:
        ctx.prec=90;D=Decimal;one=D(1);guard=D('1e-40')
        q=(D(4*K)/D.from_float(float(delta))).ln()
        eps=D.from_float(float(log_tolerance))
        for j in range(K):
            vals=[D.from_float(float(x)) for x in Y[j]]
            mean=sum(vals,D(0))/D(M)
            sd=(sum(((x-mean)**2 for x in vals),D(0))/D(M-1)).sqrt()
            cc=D.from_float(float(c[j]));eta=D.from_float(float(error[j]))+guard
            cm=max(one,cc-eta);cp=cc+eta
            radius=(2*q/D(M)).sqrt()*(sd+eta*(D(M)/D(M-1)).sqrt())+7*cp*q/(3*D(M-1))+guard
            lo=max(one,mean-radius-eta);hi=min(cp,mean+radius+eta)
            fail=lo>hi
            if fail:lo=one;hi=cp
            nl=cm/hi;nu=cp/lo
            # A conversion margin prevents a selected float midpoint from
            # exceeding the declared logarithmic precision at a rounded edge.
            selected=(nu/nl).ln()<=2*eps-D('1e-12') and not fail
            ans['lower'].append(np.nextafter(float(lo),-np.inf))
            ans['upper'].append(np.nextafter(float(hi),np.inf))
            ans['N_lower'].append(np.nextafter(float(nl),-np.inf))
            ans['N_upper'].append(np.nextafter(float(nu),np.inf))
            ans['N_report'].append(float((nl*nu).sqrt()))
            ans['selected'].append(selected);ans['failure'].append(fail)
            ans['center'].append(float(mean));ans['radius'].append(np.nextafter(float(radius),np.inf))
    return {k:np.asarray(v) for k,v in ans.items()}


def _paired_legendre_check(X,times,tol=1e-10):
    n=len(X);M=n//2;u=np.sum(X[:2*M:2]*X[1:2*M:2],axis=1)
    L=cutoff(float(np.min(times)),tol);ell=np.arange(L+1)
    coefs=np.exp(-2*np.asarray(times)[:,None]*ell*(ell+1))*(2*ell+1)
    Y=coefs@np.array([eval_legendre(l,u) for l in ell])
    c=coefs.sum(axis=1);error=np.array([tail_bound(float(t),L) for t in times])
    return Y,c,error,L

# Production evaluator. The Legendre recurrence above is retained only as the
# algebraically independent spectral check. These definitions replace pair
# evaluation by a Chebyshev recurrence with an explicit rounding envelope.
@lru_cache(maxsize=32)
def chebyshev_coefficients(times_tuple,tol):
    """Nonnegative coefficients of the identical complete-eigenspace polynomial.

    P_l(cos theta) = sum_j a_j a_(l-j) cos((l-2j)theta),
    a_j = binomial(2j,j)/4^j. All conversion terms are nonnegative.
    Decimal.exp is correctly rounded; precision 70 leaves a negligible margin
    compared with subsequent binary64 rounding (at most 2u*c here).
    """
    if tail_bound(min(times_tuple),256)>tol:
        raise ValueError('production rounding certificate supports degree at most256')
    L=cutoff(min(times_tuple),tol)
    if L>256:raise ValueError('production rounding certificate supports degree at most256')
    with localcontext() as ctx:
        ctx.prec=70
        aa=[Decimal(math.comb(2*j,j))/Decimal(4**j) for j in range(L+1)]
        allbeta=[]
        for tv in times_tuple:
            td=Decimal.from_float(float(tv));beta=[Decimal(0)]*(L+1)
            for l in range(L+1):
                cl=Decimal(2*l+1)*(-2*td*Decimal(l*(l+1))).exp()
                for j in range(l+1):
                    k=abs(l-2*j);beta[k]+=cl*aa[j]*aa[l-j]
            allbeta.append([float(x) for x in beta])
    return np.array(allbeta),L


def _chebyshev_evaluate(C,X,times,tol):
    beta,L=chebyshev_coefficients(tuple(float(t) for t in times),tol)
    # X is interpreted as its exact radial projection to the unit sphere.
    # The measured norm error, outward margin, dot products and clipping are
    # included in delta_x. Binary64 IEEE round-to-nearest is assumed.
    norm_error=np.max(np.abs(np.sum(X*X,axis=1)-1))
    C=np.clip(C,-1,1)
    K=np.broadcast_to(beta[:,0].reshape((-1,)+(1,)*C.ndim),(len(times),)+C.shape).copy()
    p0=np.ones_like(C);p1=C
    K+=beta[:,1].reshape((-1,)+(1,)*C.ndim)*p1
    for l in range(2,L+1):
        p=2*C*p1-p0
        # This checked bound makes each recurrence's local absolute error <=12u.
        if np.max(np.abs(p))>2:
            raise FloatingPointError('Chebyshev recurrence leaves certified envelope')
        K+=beta[:,l].reshape((-1,)+(1,)*C.ndim)*p
        p0,p1=p1,p
    c=beta.sum(axis=1)
    # T_l' <=l²; local errors propagate through |U_j|<=j+1.
    # Accumulation and coefficient-conversion terms are bounded separately.
    error=_kernel_error_upper(beta,c,times,L,norm_error)
    if np.min(K)<-np.max(error):
        raise FloatingPointError('material heat-kernel positivity violation')
    return K,c,error,L


def _kernel_error_upper(beta,c,times,degree,norm_error):
    """Accumulate the documented positive error envelope entirely upward.

    One final nextafter after binary reductions need not enclose all earlier
    rounding. Here every sum/product in the envelope uses Decimal80 ceiling;
    the supplied binary coefficients, diagonal and observed norm error are
    treated as exact inputs to that envelope.
    """
    with localcontext() as ctx:
        ctx.prec=80
        ctx.rounding=ROUND_CEILING
        D=Decimal
        u=D.from_float(2.**-53)
        dx=D(8)*(D.from_float(float(norm_error))+D(16)*u)
        degree_error=[D(j*j)*dx+D(6*j*(j-1))*u for j in range(degree+1)]
        errors=[]
        for coefficients,diagonal,t in zip(beta,c,times):
            rounding=sum((D.from_float(float(b))*e for b,e in zip(coefficients,degree_error)),D(0))
            rounding+=D(32*(degree+1))*u*D.from_float(float(diagonal))
            envelope=D.from_float(tail_bound(float(t),degree))+rounding+D('1e-50')
            errors.append(_float_upper(envelope))
        return np.array(errors)


def pair_kernels(X,times,tol=1e-10):
    X,_,_=validate(X)
    times=np.atleast_1d(times)
    if np.any(~np.isfinite(times)) or np.any(times<=0):
        raise ValueError('finite positive times required')
    K,c,error,L=_chebyshev_evaluate(X@X.T,X,times,tol)
    for j in range(len(times)):np.fill_diagonal(K[j],c[j])
    return K,c,error,L


def paired_kernels(X,times,tol=1e-10):
    """Evaluate consecutive pairs of already validated independent units.

    Coordinates are checked here, but sampling design and ancestry are not.
    An odd final unit is unused. Use inference.paired_inference for reporting.
    """
    X,_,_=validate(X)
    times=np.atleast_1d(times)
    if np.any(~np.isfinite(times)) or np.any(times<=0):raise ValueError('finite positive times required')
    M=len(X)//2
    C=np.sum(X[:2*M:2]*X[1:2*M:2],axis=1)
    return _chebyshev_evaluate(C,X,np.atleast_1d(times),tol)

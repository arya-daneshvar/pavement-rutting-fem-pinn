"""Error-compensated CSR dot products on platforms without wider floats."""
import numpy as np
from numba import njit

@njit(cache=True,fastmath=False)
def sparse_residual(indptr,indices,data,u,force):
    out=np.empty(len(force))
    splitter=134217729.
    for i in range(len(force)):
        total=0.;correction=0.
        for j in range(indptr[i],indptr[i+1]):
            a=data[j];b=u[indices[j]];product=a*b
            ca=splitter*a;ah=ca-(ca-a);al=a-ah
            cb=splitter*b;bh=cb-(cb-b);bl=b-bh
            product_error=((ah*bh-product)+ah*bl+al*bh)+al*bl
            value=total+product
            if abs(total)>=abs(product):summation_error=(total-value)+product
            else:summation_error=(product-value)+total
            correction+=summation_error+product_error
            total=value
        out[i]=(force[i]-total)-correction
    return out

def verify():
    # Exactly representable products with catastrophic ordinary cancellation.
    p=np.array([0,3]);indices=np.array([0,1,2]);values=np.array([1e16,1.,-1e16])
    result=sparse_residual(p,indices,values,np.ones(3),np.zeros(1))
    assert result[0]==-1.
    # Decimal reference independently evaluates represented binary64 values.
    from decimal import Decimal,localcontext
    rng=np.random.default_rng(1729);a=rng.normal(size=100)*1e12;b=rng.normal(size=100)*1e-4
    with localcontext() as ctx:
        ctx.prec=80
        exact=-sum((Decimal(float(x))*Decimal(float(y)) for x,y in zip(a,b)),Decimal(0))
        got=sparse_residual(np.array([0,100]),np.arange(100),a,b,np.zeros(1))[0]
        assert abs(Decimal(float(got))-exact)<=Decimal('1e-6')
    return dict(cancellation_fixture_pass=True,decimal_80_digit_reference_pass=True)

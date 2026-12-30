from flint import fmpq,fmpq_poly,ctx,arb,acb
ctx.prec=176
z=fmpq_poly([0,1]);c=fmpq(1,3);e=(z*z-c)**2*z*(z+1)
print(e,e.complex_roots())
for a,k in e.complex_roots():
    print(a.real,a.imag==0,a.imag.is_zero(),float(a.real),a.real.rel_accuracy_bits())
print(divmod(e,z),list(e),e.degree(),e.numer(),e.denom())

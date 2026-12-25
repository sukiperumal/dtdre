"""IDEAS scans have zeros outside the head, which makes CAT12 treat them as skull-stripped. Replace those zeros with faint noise.
usage: fill.py <scan.nii>  (overwritten)"""
import sys,numpy as np,nibabel as nib
p=sys.argv[1];im=nib.load(p);d=np.array(im.get_fdata(),np.float32);z=d<=0
s=np.percentile(d[~z],50)*0.02;rng=np.random.default_rng(1)
d[z]=np.abs(rng.normal(0,s,int(z.sum())))+s*.05
h=im.header.copy();h.set_data_dtype(np.float32);h['scl_slope']=1;h['scl_inter']=0
o=nib.Nifti1Image(d,im.affine,h);nib.save(o,p);print(p,'filled share %.2f'%z.mean(),'noise',s.round(1))

"""Mean grey matter per Brainnetome region (8 mm smoothing, as in ESPT) and total intracranial volume for CAT12 output.
usage: regions.py <246_mask.nii> <work folder> <out.csv>"""
import sys,re,csv,glob,numpy as np,nibabel as nib
from scipy.ndimage import gaussian_filter,map_coordinates
mask,work,out=sys.argv[1:]
mk=nib.load(mask);lab=np.rint(mk.get_fdata()).astype(int);lv=lab[lab>0]
mm=nib.affines.apply_affine(mk.affine,np.argwhere(lab>0))
def rois(path,fwhm=8.):
    im=nib.load(path);d=np.nan_to_num(im.get_fdata());z=np.abs(np.diag(im.affine)[:3])
    d=gaussian_filter(d,fwhm/2.3548/z,mode='constant');c=nib.affines.apply_affine(np.linalg.inv(im.affine),mm)
    v=map_coordinates(d,c.T,order=1);return np.bincount(lv,v,247)[1:]/np.bincount(lv,minlength=247)[1:]
with open(out,'w') as f:
    w=csv.writer(f);w.writerow(['sub','tiv','iqr']+[f'r{i}' for i in range(1,247)])
    for p in sorted(glob.glob(work+'/*/mri/mwp1*.nii')):
        s=re.search(r'mwp1s(\d+)\.nii',p)[1];xs=glob.glob(f'{work}/{s}/report/cat_s{s}.xml')
        if not xs: print('no report:',s);continue
        x=open(xs[0]).read()
        g=lambda t:re.search(rf'<{t}>\s*([0-9.]+)\s*</{t}>',x)
        w.writerow([s,g('vol_TIV')[1],g('IQR')[1] if g('IQR') else '',*rois(p).round(5)])

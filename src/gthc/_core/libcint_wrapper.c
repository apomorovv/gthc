/* A group holds all selected AO pairs from one shell pair. Each call owns
   whole rows of shell pairs, so workers can mirror entries without locks. */
#include <cint_funcs.h>
#include <stdint.h>
#include <stdlib.h>
_Static_assert(sizeof(FINT) == sizeof(int32_t), "This wrapper requires 32-bit PySCF integral indices");

int metric_rows(CINTIntegralFunction *eri, CINTOpt *opt, FINT *atm, int natm,
                FINT *bas, int nbas, double *env, int *shell, int *dims,
                int *offset, int *member, int *component, double *out,
                int n, int first, int stop)
{
    double *buf = NULL;
    size_t capacity = 0;
    for (int a = first; a < stop; ++a) {
        for (int b = 0; b <= a; ++b) {
            int sh[4] = {shell[2*a], shell[2*a+1], shell[2*b], shell[2*b+1]};
            size_t nleft = dims[a], need = nleft * dims[b];
            if (need > capacity) {
                double *ptr = realloc(buf, need * sizeof(*buf));
                if (!ptr) { free(buf); return 1; }
                buf = ptr;
                capacity = need;
            }
            int has_value = eri(buf, NULL, sh, atm, natm, bas, nbas, env, opt, NULL) != 0;
            for (int u = offset[a]; u < offset[a+1]; ++u) {
                int i = member[u];
                for (int v = offset[b]; v < offset[b+1]; ++v) {
                    int j = member[v];
                    double val = has_value ? buf[component[u] + nleft*component[v]] : 0.;
                    out[(size_t)i*n+j] = val;
                    out[(size_t)j*n+i] = val;
                }
            }
        }
    }
    free(buf);
    return 0;
}

int rectangle_rows(CINTIntegralFunction *eri,CINTOpt *opt,FINT *atm,int natm,
 FINT *bas,int nbas,double *env,int *ls,int *ld,int *lo,int *lm,int *lc,
 int *rs,int *rd,int *ro,int *rm,int *rc,double *out,int np,int nr,int start,int end)
{
 double *buf=NULL;size_t cap=0;
 for(int a=start;a<end;a++)for(int b=0;b<nr;b++){
   int sh[4]={ls[2*a],ls[2*a+1],rs[2*b],rs[2*b+1]};
   size_t nw=(size_t)ld[a]*rd[b];
   if(nw>cap){double *tmp=realloc(buf,nw*sizeof(*buf));if(!tmp){free(buf);return 1;}buf=tmp;cap=nw;}
   int nz=eri(buf,NULL,sh,atm,natm,bas,nbas,env,opt,NULL)!=0;
   for(int s=lo[a];s<lo[a+1];s++){
     double *row=out+(size_t)lm[s]*np;
     for(int t=ro[b];t<ro[b+1];t++)
       row[rm[t]]=nz?buf[lc[s]+(size_t)ld[a]*rc[t]]:0.;
   }
 }
 free(buf);return 0;
}


/* The grid integral returns a contiguous vector of points for each AO pair.
   Pass the absolute shell numbers once and the point interval explicitly. */
int potential_rows(CINTIntegralFunction *integral, CINTOpt *opt, FINT *atm, int natm,
                   FINT *bas, int nbas, double *env, int *shell, int *ao_dim,
                   int *offset, int *member, int *component, double *out,
                   int nq, int first, int stop)
{
    const int qblock = 192;
    size_t max_ao = 1;
    for (int a=first; a<stop; ++a) {
        size_t width = (size_t)ao_dim[2*a] * ao_dim[2*a+1];
        if (width > max_ao) max_ao = width;
    }
    double *buf = malloc(sizeof(*buf)*qblock*max_ao);
    if (!buf) return 1;
    for (int a=first; a<stop; ++a) {
        for (int g=0; g<nq; g+=qblock) {
            int count = nq-g < qblock ? nq-g : qblock;
            int dims[3] = {ao_dim[2*a], ao_dim[2*a+1], count};
            int sh[4] = {shell[2*a], shell[2*a+1], g, g+count};
            int filled = integral(buf, dims, sh, atm, natm, bas, nbas, env, opt, NULL) != 0;
            for (int u=offset[a]; u<offset[a+1]; ++u) {
                double *dst = out + (size_t)member[u]*nq + g;
                double *src = buf + (size_t)component[u]*count;
                for (int q=0; q<count; ++q) dst[q] = filled ? src[q] : 0.;
            }
        }
    }
    free(buf);
    return 0;
}

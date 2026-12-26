/* PySCF RDM completion/reordering algebra translated to compiled loops.
 * Copyright 2014-2021 The PySCF Developers. All Rights Reserved.
 * Modifications: local compiled implementation, 2026.
 * Licensed under the Apache License, Version 2.0.
 * https://www.apache.org/licenses/LICENSE-2.0
 * Distributed WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
 */
#include <stdlib.h>
#include <stddef.h>
static size_t idx6(int n,int a,int b,int c,int d,int e,int f) {
 return (((((size_t)a*n+b)*n+c)*n+d)*n+e)*n+f;
}
static size_t idx8(int n,int a,int b,int c,int d,int e,int f,int g,int h) {
 return (idx6(n,a,b,c,d,e,f)*n+g)*n+h;
}
static void load(int n,double *a,const double *d,int *c) {
 for(int q=0;q<n;q++)for(int s=0;s<n;s++)for(int u=0;u<n;u++)for(int w=0;w<n;w++)
  a[((q*n+s)*n+u)*n+w]=d[idx8(n,c[0],q,c[1],s,c[2],u,c[3],w)];
}
static void swap(int n,int kind,int *c,double **ap,double **bp,const double *d3,double *d4) {
 double *a=*ap,*b=*bp;
 int i=c[0],j=c[1],k=c[2],l=c[3];
 for(int q=0;q<n;q++)for(int s=0;s<n;s++)for(int u=0;u<n;u++)for(int w=0;w<n;w++) {
  double v;
  if(kind==0){v=a[((s*n+q)*n+u)*n+w];
   if(s==j)v-=d3[idx6(n,i,q,k,u,l,w)];
   if(q==i)v+=d3[idx6(n,j,s,k,u,l,w)];}
  else if(kind==1){v=a[((q*n+u)*n+s)*n+w];
   if(u==k)v-=d3[idx6(n,i,q,j,s,l,w)];
   if(s==j)v+=d3[idx6(n,i,q,k,u,l,w)];}
  else {v=a[((q*n+s)*n+w)*n+u];
   if(w==l)v-=d3[idx6(n,i,q,j,s,k,u)];
   if(u==k)v+=d3[idx6(n,i,q,j,s,l,w)];}
  b[((q*n+s)*n+u)*n+w]=v;
 }
 int t=c[kind];c[kind]=c[kind+1];c[kind+1]=t;
 for(int q=0;q<n;q++)for(int s=0;s<n;s++)for(int u=0;u<n;u++)for(int w=0;w<n;w++)
  d4[idx8(n,c[0],q,c[1],s,c[2],u,c[3],w)]=b[((q*n+s)*n+u)*n+w];
 *ap=b;*bp=a;
}
static void chain(int n,int *c,double **a,double **b,const double *d3,double *d4){
 int steps[5]={2,1,2,1,2};for(int z=0;z<5;z++)swap(n,steps[z],c,a,b,d3,d4);
}
int complete4(int n,const double *d3,double *d4){
 size_t n4=(size_t)n*n*n*n;
 double *base=malloc(2*n4*sizeof(double));if(!base)return -1;
 double *a=base,*b=base+n4;
 for(int i=0;i<n;i++)for(int k=0;k<=i;k++)for(int j=0;j<=k;j++)for(int l=0;l<=j;l++){
  int c[4]={i,j,k,l};load(n,a,d4,c);chain(n,c,&a,&b,d3,d4);
  swap(n,0,c,&a,&b,d3,d4);chain(n,c,&a,&b,d3,d4);
  c[0]=i;c[1]=j;c[2]=k;c[3]=l;load(n,a,d4,c);
  swap(n,0,c,&a,&b,d3,d4);chain(n,c,&a,&b,d3,d4);
  c[0]=i;c[1]=l;c[2]=j;c[3]=k;load(n,a,d4,c);
  swap(n,0,c,&a,&b,d3,d4);chain(n,c,&a,&b,d3,d4);
 }
 free(base);return 0;
}
void reorder4(int n,const double *d1,const double *d2,const double *d3,double *d4){
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int t=0;t<n;t++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,t,u,q,w)]-=d3[idx6(n,p,w,r,s,t,u)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int t=0;t<n;t++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,t,u,s,w)]-=d3[idx6(n,p,q,r,w,t,u)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int t=0;t<n;t++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,t,u,u,w)]-=d3[idx6(n,p,q,r,s,t,w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int v=0;v<n;v++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,q,u,v,w)]-=d3[idx6(n,p,u,r,s,v,w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int v=0;v<n;v++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,s,u,v,w)]-=d3[idx6(n,p,q,r,u,v,w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int s=0;s<n;s++) for(int t=0;t<n;t++) for(int u=0;u<n;u++) for(int v=0;v<n;v++) for(int w=0;w<n;w++) d4[idx8(n,p,q,q,s,t,u,v,w)]-=d3[idx6(n,p,s,t,u,v,w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int s=0;s<n;s++) for(int t=0;t<n;t++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,q,s,t,u,s,w)]-=d2[(((p*n+w)*n+t)*n+u)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int s=0;s<n;s++) for(int t=0;t<n;t++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,q,s,t,u,u,w)]-=d2[(((p*n+s)*n+t)*n+w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,q,u,u,w)]-=d2[(((p*n+w)*n+r)*n+s)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,q,u,s,w)]-=d2[(((p*n+u)*n+r)*n+w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,s,u,q,w)]-=d2[(((p*n+w)*n+r)*n+u)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int r=0;r<n;r++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,r,s,s,u,u,w)]-=d2[(((p*n+q)*n+r)*n+w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int v=0;v<n;v++) for(int w=0;w<n;w++) d4[idx8(n,p,q,q,s,s,u,v,w)]-=d2[(((p*n+u)*n+v)*n+w)];
 for(int p=0;p<n;p++) for(int q=0;q<n;q++) for(int s=0;s<n;s++) for(int u=0;u<n;u++) for(int w=0;w<n;w++) d4[idx8(n,p,q,q,s,s,u,u,w)]-=d1[w*n+p];
}

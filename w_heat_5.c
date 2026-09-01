/*
 *	Single-phase thermal Lattice Boltzmann code with constant temperature boundary conditions
 *  This version uses periodic boundary conditions in the horizontal direction
 *  Created by Stuart Bartlett on 24/05/2012.
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>
#include <float.h>

#define i_3  0.33333333333333
#define t_3  0.66666666666667
#define i_6  0.16666666666667
#define i_9  0.11111111111111
#define f_9  0.44444444444444
#define i_12 0.083333333333333
#define i_36 0.027777777777778
#define t_i7 1.7142857142857

// Constants for random number generator (sourse: Numerical Recipes)
#define IM1 2147483563
#define IM2 2147483399
#define AM (1.0/IM1)
#define IMM1 (IM1-1)
#define IA1 40014
#define IA2 40692
#define IQ1 53668
#define IQ2 52774
#define IR1 12211
#define IR2 3791
#define NTAB 32
#define NDIV (1+IMM1/NTAB)
#define EPS 1.2e-7
#define RNMX (1.0-EPS)

long seed;

// Random number generator

float ran2(long *idum)
{
	int j;
	long k;
	static long idum2=123456789;
	static long iy=0;
	static long iv[NTAB];
	float temp;
	
	if (*idum <= 0) {
		if (-(*idum) < 1) *idum=1;
		else *idum = -(*idum);
		idum2=(*idum);
		for (j=NTAB+7;j>=0;j--) {
			k=(*idum)/IQ1;
			*idum=IA1*(*idum-k*IQ1)-k*IR1;
			if (*idum < 0) *idum += IM1;
			if (j < NTAB) iv[j] = *idum;
		}
		iy=iv[0];
	}
	k=(*idum)/IQ1;
	*idum=IA1*(*idum-k*IQ1)-k*IR1;
	if (*idum < 0) *idum += IM1;
	k=idum2/IQ2;
	idum2=IA2*(idum2-k*IQ2)-k*IR2;
	if (idum2 < 0) idum2 += IM2;
	j=iy/NDIV;
	iy=iv[j]-idum2;
	iv[j] = *idum;
	if (iy < 1) iy += IMM1;
	if ((temp=AM*iy) > RNMX) return RNMX;
	else return temp;
}

// Velocity and internal energy distribution functions move along their respective velocity vectors (streaming step)
void bb_per_bc(double *f,double *f_0,double *g,double *g_0,int t_cs,int div,int y_s){
	int j;
	size_t l_1=(y_s-1)*sizeof(double),l_2=(size_t)(div-1)*y_s*sizeof(double);
	
	// Horizontally pointing distributions simply move as a block
	memcpy(&f[t_cs+y_s],&f_0[t_cs],l_2);				// Move f_1s to the right
	memcpy(&f[3*t_cs],&f_0[3*t_cs+y_s],l_2);			// Move f_3s to the left
	memcpy(&g[t_cs+y_s],&g_0[t_cs],l_2);				// Move g_1s to the right
	memcpy(&g[3*t_cs],&g_0[3*t_cs+y_s],l_2);			// Move g_3s to the left
	
	// Now correct the positions of the exchanged distributions (those with diagonal unit vectors)
	memmove(&f[5*t_cs],&f[5*t_cs+1],l_1);				// Move leftmost column of f_5s up
	memmove(&f[7*t_cs-y_s],&f[7*t_cs-y_s+1],l_1);		// Move rightmost column of f_6s up
	memmove(&f[8*t_cs-y_s+1],&f[8*t_cs-y_s],l_1);		// Move rightmost column of f_7s down
	memmove(&f[8*t_cs+1],&f[8*t_cs],l_1);				// Move leftmost column of f_8s down
	memmove(&g[5*t_cs],&g[5*t_cs+1],l_1);				// Move leftmost column of g_5s up
	memmove(&g[7*t_cs-y_s],&g[7*t_cs-y_s+1],l_1);		// Move rightmost column of g_6s up
	memmove(&g[8*t_cs-y_s+1],&g[8*t_cs-y_s],l_1);		// Move rightmost column of g_7s down
	memmove(&g[8*t_cs+1],&g[8*t_cs],l_1);				// Move leftmost column of g_8s down
	
	// Other distributions must be moved one column at a time
	for(j=0;j<div;j++){
		memcpy(&f[2*t_cs+j*y_s],&f_0[2*t_cs+j*y_s+1],l_1);			// Move this column of f_2s up
		memcpy(&f[4*t_cs+j*y_s+1],&f_0[4*t_cs+j*y_s],l_1);			// Move this column of f_4s down
		memcpy(&g[2*t_cs+j*y_s],&g_0[2*t_cs+j*y_s+1],l_1);			// Move this column of g_2s up
		memcpy(&g[4*t_cs+j*y_s+1],&g_0[4*t_cs+j*y_s],l_1);			// Move this column of g_4s down
		
		if(j<div-1){
			memcpy(&f[5*t_cs+(j+1)*y_s],&f_0[5*t_cs+j*y_s+1],l_1);	// Move this column of f_5s up and to the right
			memcpy(&f[6*t_cs+j*y_s],&f_0[6*t_cs+(j+1)*y_s+1],l_1);	// Move this column of f_6s up and to the left
			memcpy(&f[7*t_cs+j*y_s+1],&f_0[7*t_cs+(j+1)*y_s],l_1);	// Move this column of f_7s down and to the left
			memcpy(&f[8*t_cs+(j+1)*y_s+1],&f_0[8*t_cs+j*y_s],l_1);	// Move this column of f_8s down and to the right
			memcpy(&g[5*t_cs+(j+1)*y_s],&g_0[5*t_cs+j*y_s+1],l_1);	// Move this column of g_5s up and to the right
			memcpy(&g[6*t_cs+j*y_s],&g_0[6*t_cs+(j+1)*y_s+1],l_1);	// Move this column of g_6s up and to the left
			memcpy(&g[7*t_cs+j*y_s+1],&g_0[7*t_cs+(j+1)*y_s],l_1);	// Move this column of g_7s down and to the left
			memcpy(&g[8*t_cs+(j+1)*y_s+1],&g_0[8*t_cs+j*y_s],l_1);	// Move this column of g_8s down and to the right
		}
		
		f[2*t_cs+(j+1)*y_s-1]=f_0[4*t_cs+(j+1)*y_s-1];	// f_4s bounce back to become f_2s
		f[4*t_cs+j*y_s]=f_0[2*t_cs+j*y_s];				// f_2s bounce back to become f_4s
		f[5*t_cs+(j+1)*y_s-1]=f_0[7*t_cs+(j+1)*y_s-1];	// f_7s bounce back to become f_5s
		f[6*t_cs+(j+1)*y_s-1]=f_0[8*t_cs+(j+1)*y_s-1];	// f_8s bounce back to become f_6s
		f[7*t_cs+j*y_s]=f_0[5*t_cs+j*y_s];				// f_5s bounce back to become f_7s
		f[8*t_cs+j*y_s]=f_0[6*t_cs+j*y_s];				// f_6s bounce back to become f_8s
		g[2*t_cs+(j+1)*y_s-1]=g_0[4*t_cs+(j+1)*y_s-1];	// g_4s bounce back to become g_2s
		g[4*t_cs+j*y_s]=g_0[2*t_cs+j*y_s];				// g_2s bounce back to become g_4s
		g[5*t_cs+(j+1)*y_s-1]=g_0[7*t_cs+(j+1)*y_s-1];	// g_7s bounce back to become g_5s
		g[6*t_cs+(j+1)*y_s-1]=g_0[8*t_cs+(j+1)*y_s-1];	// g_8s bounce back to become g_6s
		g[7*t_cs+j*y_s]=g_0[5*t_cs+j*y_s];				// g_5s bounce back to become g_7s
		g[8*t_cs+j*y_s]=g_0[6*t_cs+j*y_s];				// g_6s bounce back to become g_8s
	}
}

// Density, temperature, wall correction, equilibria and collision in one sweep
void collide(double *f,double *g,double *eps,double *u,double T_a,double T_b,
             double e_0,double i_e_0,int *e_is,double b_g0,
             double i_tau_v,double i_tau_c,double c,int div,int y_s,int t_cs){
	int i,j,k,p;
	double rho_i,i_rho,e_i,ux,uy,u_sq,l_t,e_du,en_def;
	double f_l[9],g_l[9],f_e[9],g_e[9];

	for(j=0;j<div;j++){
		for(i=0;i<y_s;i++){
			p=j*y_s+i;

			for(k=0;k<9;k++){
				f_l[k]=f[k*t_cs+p];
				g_l[k]=g[k*t_cs+p];
			}

			rho_i=f_l[0]+f_l[1]+f_l[2]+f_l[3]+f_l[4]+f_l[5]+f_l[6]+f_l[7]+f_l[8];
			i_rho=1.0/rho_i;
			e_i=(g_l[0]+g_l[1]+g_l[2]+g_l[3]+g_l[4]+g_l[5]+g_l[6]+g_l[7]+g_l[8])*i_rho;

			// Constant temperature boundaries
			if(i==0){
				en_def=rho_i*(T_b-e_i);
				e_i=T_b;
				g_l[4]+=t_3*en_def;
				g_l[7]+=i_6*en_def;
				g_l[8]+=i_6*en_def;
			}
			else if(i==y_s-1){
				en_def=rho_i*(T_a-e_i);
				e_i=T_a;
				g_l[2]+=t_3*en_def;
				g_l[5]+=i_6*en_def;
				g_l[6]+=i_6*en_def;
			}

			// Compute equilibrium distributions
			ux=i_rho*(f_l[1]-f_l[3]+f_l[5]-f_l[6]-f_l[7]+f_l[8]);
			uy=i_rho*(f_l[2]-f_l[4]+f_l[5]+f_l[6]-f_l[7]-f_l[8]);
			u_sq=ux*ux+uy*uy;
			l_t=-1.5*u_sq;

			f_e[0]=f_9*rho_i*(1+l_t);
			g_e[0]=-t_3*rho_i*e_i*u_sq;
			for(k=1;k<5;k++){
				e_du=e_is[2*k]*ux+e_is[2*k+1]*uy;
				f_e[k]=i_9*rho_i*(1+3*e_du+4.5*e_du*e_du+l_t);
				g_e[k]=i_9*rho_i*e_i*(1.5+1.5*e_du+4.5*e_du*e_du+l_t);
				e_du=e_is[2*(k+4)]*ux+e_is[2*(k+4)+1]*uy;
				f_e[k+4]=i_36*rho_i*(1+3*e_du+4.5*e_du*e_du+l_t);
				g_e[k+4]=i_36*rho_i*e_i*(3+6*e_du+4.5*e_du*e_du+l_t);
			}

			// Apply collision step
			for(k=0;k<9;k++){
				f[k*t_cs+p]=f_l[k]+f_e[k]*(i_tau_v+b_g0*i_e_0*(e_i-e_0)*c*(e_is[2*k+1]-uy))-i_tau_v*f_l[k];
				g[k*t_cs+p]=g_l[k]+i_tau_c*(g_e[k]-g_l[k]);
			}

			eps[p]=e_i;
			u[p]=ux;
			u[t_cs+p]=uy;
		}
	}
}

// Calculate local contribution to the Nusselt number
double calc_Nu_local(double *u_y,double *eps,int t_cs){
	int i;
	double t_sum=0.0;
	for(i=0;i<t_cs;i++){
		t_sum+=eps[i]*u_y[i];
	
	}
	return t_sum;
}

int main(int argc, char **argv){
	
	// Declare constants etc.
	int i,j,k,t;
	int num_procs,rank,div,t_cs,left,right;
	int x_s=512;
	int y_s=x_s/2;							// Grid size
	double Ra=2e5;
	double i_nds=1.0/(y_s*x_s);
	int t_end=1e5,t_int=t_end/100;
	int e_is[18]={0,0,1,0,0,1,-1,0,0,-1,1,1,-1,1,-1,-1,1,-1};	// Velocity unit vectors
	int run=1;
	double Pr=1.0;							// Prandtl number
	double T_a=1.0,T_b=0.0,del_T=T_a-T_b;	// Boundary temperatures
	double T_0=0.5*(T_a+T_b);				// Average temperature
	double e_0=T_0;							// Average internal energy
	double i_e_0=1.0/e_0;					// Inverse average internal energy
	double c=sqrt(3.0*T_0);					// Lattice spacing (function of the average thermal energy (speed of sound))
	double H=y_s*c;							// Domain size
	double b_g0;							// Thermal expansion multiplied by gravitational acceleration
	double tau_v;							// Momentum relaxation time-scale
	double tau_c;							// Thermal relaxation time-scale
	double nu;								// Momentum diffusivity (viscosity)
	double chi;								// Thermal diffusivity
	double l_sum,i_tau_v,i_tau_c,Nu,H_i_chi_del_T;
	double *eps,*u,*u_x_all,*u_y_all,*e_all;// Pointers for grids
	double *f_a,*f_b,*g_a,*g_b,*f_t,*g_t;
	double t_1,t_2;
	char d_out[32],run_st[8];

	FILE *fout_1,*fout_2,*fin;
	
	MPI_Status status;
	MPI_Init(&argc,&argv);
	MPI_Comm_size(MPI_COMM_WORLD,&num_procs);
	MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    
	// seed = -(long)(time(NULL) + 7919L*rank);	// Seed random number generator
	seed = -12345L - 7919L*rank;				// Seed random number generator (fixed for reproducibility)
	div=x_s/num_procs;							// Calculate labour division
	t_cs=div*y_s;								// Total grid cells in block

	// Check the decomposition is valid: x_s must divide evenly and each block needs >=2 columns
	if(x_s%num_procs!=0 || div<2){
		if(rank==0){
			fprintf(stderr,"Invalid decomposition: x_s=%d must be divisible by num_procs=%d with at least 2 columns per rank (got div=%d)\n",x_s,num_procs,div);
		}
		MPI_Abort(MPI_COMM_WORLD,1);
	}

	left=rank-1;
	right=rank+1;
	if(rank==0){
		left=num_procs-1;
	}
	if(rank==num_procs-1){
		right=0;
	}
	
	// Assign memory for arrays
	eps=malloc(t_cs*sizeof(double));
	u=malloc(2*t_cs*sizeof(double));
	e_all=NULL; u_x_all=NULL; u_y_all=NULL; fout_1=NULL; fout_2=NULL;
	if(rank==0){
		e_all=malloc(y_s*x_s*sizeof(double));
		u_x_all=malloc(y_s*x_s*sizeof(double));
		u_y_all=malloc(y_s*x_s*sizeof(double));
	}
	
	f_a=malloc(9*t_cs*sizeof(double));
	f_b=malloc(9*t_cs*sizeof(double));
	g_a=malloc(9*t_cs*sizeof(double));
	g_b=malloc(9*t_cs*sizeof(double));
	
	if(eps==NULL||u==NULL||f_a==NULL||f_b==NULL||g_a==NULL||g_b==NULL||(rank==0&&(e_all==NULL||u_x_all==NULL||u_y_all==NULL))){
		fprintf(stderr,"Rank %d: allocation failed\n",rank);
		MPI_Abort(MPI_COMM_WORLD,2);
	}

	// Fluid properties
	tau_v=0.58;
	tau_c=0.5*((tau_v-0.5)/Pr+1.0);
	nu=i_3*(tau_v-0.5)*c*c;
	chi=2.0*i_3*(tau_c-0.5)*c*c;
	i_tau_v=1.0/tau_v;
	i_tau_c=1.0/tau_c;
	H_i_chi_del_T=H/(chi*del_T);
	
	// Adjust thermal expansion to achieve correct Rayleigh number
	b_g0=Ra*chi*nu/(pow(H,3)*(T_a-T_b));
	
	fin=fopen("all_dists.txt","r");
		
	if(fin==NULL){
		// Construct initial condition
		for(i=0;i<y_s;i++){
			for(j=0;j<div;j++){
				double T_c=T_b+(T_a-T_b)*(double)i/(double)(y_s-1);
				// double pert=0.001*(T_a-T_b)*cos(2.0*M_PI*(rank*div+j)/x_s)*sin(M_PI*(double)i/(double)(y_s-1)) ;
				eps[j*y_s+i]=T_c+0.01*(T_a-T_b)*(ran2(&seed)-0.5)*sin(M_PI*(double)i/(double)(y_s-1));
				// eps[j*y_s+i]=T_c+pert;

				u[j*y_s+i]=0.0;
				u[t_cs+j*y_s+i]=0.0;
				// Set initial distributions, assume equilibrium to start with
				f_a[j*y_s+i]=f_9;
				g_a[j*y_s+i]=0.0;
				for(k=1;k<5;k++){
					f_a[k*t_cs+j*y_s+i]=i_9;
					f_a[(k+4)*t_cs+j*y_s+i]=i_36;
					g_a[k*t_cs+j*y_s+i]=i_6*eps[j*y_s+i];
					g_a[(k+4)*t_cs+j*y_s+i]=i_12*eps[j*y_s+i];
				}
			}
		}
	}
	else{
		// Scan in system state from file
		int i_lo=rank*t_cs,i_hi=i_lo+t_cs;
		double v_in;
		// Start with velocity distributions
		for(k=0;k<9;k++){
			for(i=0;i<y_s*x_s;i++){
				if(fscanf(fin,"%lf",&v_in)!=1){
					fprintf(stderr,"Rank %d: truncated restart file in f at k=%d, i=%d\n",rank,k,i);
					MPI_Abort(MPI_COMM_WORLD,3);
				}
				if(i>=i_lo && i<i_hi) f_a[k*t_cs+i-i_lo]=v_in;
			}
		}
		// Now scan internal energy distributions
		for(k=0;k<9;k++){
			for(i=0;i<y_s*x_s;i++){
				if(fscanf(fin,"%lf",&v_in)!=1){
					fprintf(stderr,"Rank %d: truncated restart file in g at k=%d, i=%d\n",rank,k,i);
					MPI_Abort(MPI_COMM_WORLD,3);
				}
				if(i>=i_lo && i<i_hi) g_a[k*t_cs+i-i_lo]=v_in;
			}
		}
		// Finally, read in run number
		if(fscanf(fin,"%d",&run)!=1){
			fprintf(stderr,"Rank %d: restart file missing run number\n",rank);
			MPI_Abort(MPI_COMM_WORLD,3);
		}
		fclose(fin);
	}

	// Add the run number to the data output filename
	sprintf(run_st,"%d",run);
	strcpy(d_out,"opts_cT_");
	strcat(d_out,run_st);
	strcat(d_out,".txt");	
	
	// Ensure every rank has finished reading before the restart file is truncated
	MPI_Barrier(MPI_COMM_WORLD);

	if(rank==0){
		fout_1=fopen(d_out,"w");
		fout_2=fopen("all_dists_tmp.txt","w");
		if(fout_1==NULL||fout_2==NULL){
			fprintf(stderr,"Rank 0: could not open output files\n");
			MPI_Abort(MPI_COMM_WORLD,4);
		}
		fprintf(fout_1,"%d %d %d %d ",y_s,x_s,t_end,t_int);
	}
	
	t_1=MPI_Wtime();
	
	// Run simulation
	for(t=0;t<=t_end;t++){
		// Streaming step
		// Exchange leftward moving distributions
		MPI_Sendrecv(&f_a[3*t_cs],y_s,MPI_DOUBLE,left,3,&f_b[4*t_cs-y_s],y_s,MPI_DOUBLE,right,3,MPI_COMM_WORLD,&status);		// f_3
		MPI_Sendrecv(&f_a[6*t_cs],y_s,MPI_DOUBLE,left,6,&f_b[7*t_cs-y_s],y_s,MPI_DOUBLE,right,6,MPI_COMM_WORLD,&status);		// f_6
		MPI_Sendrecv(&f_a[7*t_cs],y_s,MPI_DOUBLE,left,7,&f_b[8*t_cs-y_s],y_s,MPI_DOUBLE,right,7,MPI_COMM_WORLD,&status);		// f_7
		MPI_Sendrecv(&g_a[3*t_cs],y_s,MPI_DOUBLE,left,3+20,&g_b[4*t_cs-y_s],y_s,MPI_DOUBLE,right,3+20,MPI_COMM_WORLD,&status);	// g_3
		MPI_Sendrecv(&g_a[6*t_cs],y_s,MPI_DOUBLE,left,6+20,&g_b[7*t_cs-y_s],y_s,MPI_DOUBLE,right,6+20,MPI_COMM_WORLD,&status);	// g_6
		MPI_Sendrecv(&g_a[7*t_cs],y_s,MPI_DOUBLE,left,7+20,&g_b[8*t_cs-y_s],y_s,MPI_DOUBLE,right,7+20,MPI_COMM_WORLD,&status);	// g_7
		
		// Exchange rightward moving distributions
		MPI_Sendrecv(&f_a[2*t_cs-y_s],y_s,MPI_DOUBLE,right,1,&f_b[t_cs],y_s,MPI_DOUBLE,left,1,MPI_COMM_WORLD,&status);			// f_1
		MPI_Sendrecv(&f_a[6*t_cs-y_s],y_s,MPI_DOUBLE,right,5,&f_b[5*t_cs],y_s,MPI_DOUBLE,left,5,MPI_COMM_WORLD,&status);		// f_5
		MPI_Sendrecv(&f_a[9*t_cs-y_s],y_s,MPI_DOUBLE,right,8,&f_b[8*t_cs],y_s,MPI_DOUBLE,left,8,MPI_COMM_WORLD,&status);		// f_8
		MPI_Sendrecv(&g_a[2*t_cs-y_s],y_s,MPI_DOUBLE,right,1+20,&g_b[t_cs],y_s,MPI_DOUBLE,left,1+20,MPI_COMM_WORLD,&status);	// g_1
		MPI_Sendrecv(&g_a[6*t_cs-y_s],y_s,MPI_DOUBLE,right,5+20,&g_b[5*t_cs],y_s,MPI_DOUBLE,left,5+20,MPI_COMM_WORLD,&status);	// g_5
		MPI_Sendrecv(&g_a[9*t_cs-y_s],y_s,MPI_DOUBLE,right,8+20,&g_b[8*t_cs],y_s,MPI_DOUBLE,left,8+20,MPI_COMM_WORLD,&status);	// g_8
		
		bb_per_bc(f_b,f_a,g_b,g_a,t_cs,div,y_s);				// Streaming step

		// Rest populations do not stream, and bb_per_bc never writes them
		memcpy(&f_b[0],&f_a[0],t_cs*sizeof(double));
		memcpy(&g_b[0],&g_a[0],t_cs*sizeof(double));

		f_t=f_a; f_a=f_b; f_b=f_t;
		g_t=g_a; g_a=g_b; g_b=g_t;

		collide(f_a,g_a,eps,u,T_a,T_b,e_0,i_e_0,e_is,b_g0,i_tau_v,i_tau_c,c,div,y_s,t_cs);

		if(t%t_int==0){
			l_sum=calc_Nu_local(&u[t_cs],eps,t_cs);
			MPI_Reduce(&l_sum,&Nu,1,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
			if(rank==0){
				Nu=Nu*i_nds*c*H_i_chi_del_T+1.0;
				// fprintf(fout_1,"%8.6f %8.6f ",Ra,Nu);
				fprintf(fout_1,"%g %18.14e ",Ra,Nu);
			}

			double gb=0.0,gt=0.0,gb_g,gt_g;
			for(j=0;j<div;j++){
				gb+=-3.0*eps[j*y_s]      +4.0*eps[j*y_s+1]     -eps[j*y_s+2];
				gt+= 3.0*eps[j*y_s+y_s-1]-4.0*eps[j*y_s+y_s-2] +eps[j*y_s+y_s-3];
			}
			MPI_Reduce(&gb,&gb_g,1,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
			MPI_Reduce(&gt,&gt_g,1,MPI_DOUBLE,MPI_SUM,0,MPI_COMM_WORLD);
			if(rank==0){
				double Nu_bot=H*gb_g/(2.0*c*del_T*x_s);
				double Nu_top=H*gt_g/(2.0*c*del_T*x_s);
				double Nu_wall=0.5*(fabs(Nu_bot)+fabs(Nu_top));
				fprintf(fout_1,"%18.14e %18.14e %18.14e ",Nu_bot,Nu_top,Nu_wall);
			}
		}
	}
	
	t_2=MPI_Wtime();

	// Gather and print velocity distribution values
	for(k=0;k<9;k++){
		MPI_Gather(&f_a[k*t_cs],t_cs,MPI_DOUBLE,e_all,t_cs,MPI_DOUBLE,0,MPI_COMM_WORLD);
		if(rank==0){
			for(i=0;i<y_s*x_s;i++){
				fprintf(fout_2,"%10.8f ",e_all[i]);
			}
		}
	}
	// Gather and print internal energy distribution values
	for(k=0;k<9;k++){
		MPI_Gather(&g_a[k*t_cs],t_cs,MPI_DOUBLE,e_all,t_cs,MPI_DOUBLE,0,MPI_COMM_WORLD);
		if(rank==0){
			for(i=0;i<y_s*x_s;i++){
				fprintf(fout_2,"%10.8f ",e_all[i]);
			}
		}
	}

	// Print run number and close
	if(rank==0){
		fprintf(fout_2,"%d ",run+1);
		fclose(fout_2);
		if(rename("all_dists_tmp.txt","all_dists.txt")!=0){
			fprintf(stderr,"Rank 0: failed to install restart file\n");
			MPI_Abort(MPI_COMM_WORLD,5);
		}
	}
	
	// Gather final arrays for velocity, density and internal energy density to root
	MPI_Gather(eps,t_cs,MPI_DOUBLE,e_all,t_cs,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Gather(u,t_cs,MPI_DOUBLE,u_x_all,t_cs,MPI_DOUBLE,0,MPI_COMM_WORLD);
	MPI_Gather(&u[t_cs],t_cs,MPI_DOUBLE,u_y_all,t_cs,MPI_DOUBLE,0,MPI_COMM_WORLD);
	
	// Print final arrays
	if(rank==0){
		// Print all fields
		for(i=0;i<y_s*x_s;i++){
			fprintf(fout_1,"%8.6f ",e_all[i]);
		}
		for(i=0;i<y_s*x_s;i++){
			fprintf(fout_1,"%8.6f ",c*u_x_all[i]);
		}
		for(i=0;i<y_s*x_s;i++){
			fprintf(fout_1,"%8.6f ",c*u_y_all[i]);
		}
		fprintf(fout_1,"%6.4f ",(t_2-t_1)/3600.0);
		
		fclose(fout_1);
	}
	MPI_Finalize();
}

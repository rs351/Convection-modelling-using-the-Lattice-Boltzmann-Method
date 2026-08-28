This Lattice Boltzmann code is based on the method presented in (as well as references therein): 
Peng, Y., Shu, C., & Chew, Y. T. (2003). Simplified thermal lattice Boltzmann model for incompressible thermal flows. Physical Review E, 68(2), 026701.

The code can be used to simulate convective flows at various Rayleigh numbers, subject to sufficient grid resolution at a given steady state Ma number, etc.

The code can be compiled using the following or similar command:
mpicc -O3 -Wall -Wextra -std=c99 -ffp-contract=off -o w_heat_5 w_heat_5.c -lm

And run using the following (adjust the number of processes accordingly):
mpirun -n 4 ./w_heat_5

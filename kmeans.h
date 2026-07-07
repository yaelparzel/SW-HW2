#ifndef KMEANS_H_
#define KMEANS_H_

double **run_kmeans(double **vectors, double **init_centroids, int n, int k, int d, int max_iter, double eps);

double distanceCC(double *vec1, double *vec2, int d);
double distanceVC(double *vec1, double *cluster, int d);
int isAllLessThan(double **clusters1, double **clusters2, int d, int k);
double **updateClusters(double **newClusterSum, double **oldClusters, int k, int d);
double **calcNewClusterSum(double **vectors, double **clusters, int k, int d, int n);
void free2DArray(double **arr, int rows);
void print2DArray(double **arr, int rows, int cols);

#endif
#ifndef KMEANS_H_
#define KMEANS_H_

double **run_kmeans(double **vectors, double **init_centroids, int n, int k, int dim, int max_iter, double eps);

double distanceCC(double *vec1, double *vec2, int dim);
double distanceVC(double *vec1, double *cluster, int dim);
int isAllLessThan(double **clusters1, double **clusters2, int dim, int k, double eps);
double **updateClusters(double **newClusterSum, double **oldClusters, int k, int dim);
double **calcNewClusterSum(double **vectors, double **clusters, int k, int dim, int n);
void free2DArray(double **arr, int rows);
void print2DArray(double **arr, int rows, int cols);

#endif
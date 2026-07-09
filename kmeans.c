#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "kmeans.h"

#define FALSE 0
#define TRUE 1

double **run_kmeans(double **vectors, double **init_centroids, int n, int k, int dim, int max_iter, double eps){
    double **clusters = init_centroids, **newClustersSum = NULL, **newClusters = NULL;
    int iter = max_iter;
    int result = 0;

    while (iter > 0)
    {
        newClustersSum = calcNewClusterSum(vectors, clusters, k, dim, n);
        if (newClustersSum == NULL)
        {
            free2DArray(clusters, k);
            return NULL;
        }

        newClusters = updateClusters(newClustersSum, clusters, k, dim);
        if (newClusters == NULL)
        {
            free2DArray(clusters, k);
            free2DArray(newClustersSum, k);
            return NULL;
        }

        result = isAllLessThan(clusters, newClusters, dim, k, eps);

        free2DArray(clusters, k);
        clusters = newClusters;
        newClusters = NULL;
        free2DArray(newClustersSum, k);
        newClustersSum = NULL;

        if (result == TRUE)
        {
            break;
        }
        iter--;
    }

    return clusters;
}

double distanceCC(double *vec1, double *vec2, int dim)
{
    double sum = 0.0;
    int i = 0;

    for (i = 1; i <= dim; i++)
    {
        sum += (vec1[i] - vec2[i]) * (vec1[i] - vec2[i]);
    }
    return sqrt(sum);
}

double distanceVC(double *vec1, double *cluster, int dim)
{
    double sum = 0.0;
    int i = 0;

    for (i = 0; i < dim; i++)
    {
        sum += (vec1[i] - cluster[i + 1]) * (vec1[i] - cluster[i + 1]);
    }

    return sqrt(sum);
}

int isAllLessThan(double **clusters1, double **clusters2, int dim, int k, double eps)
{
    int i = 0;
    for (i = 0; i < k; i++)
    {
        if (distanceCC(clusters1[i], clusters2[i], dim) >= eps)
        {
            return FALSE;
        }
    }

    return TRUE;
}

double **calcNewClusterSum(double **vectors, double **clusters, int k, int dim, int n)
{
    int i = 0, j = 0, minInd = 0;
    double minDist = 0, currDist = 0;
    /* Allocation of memory for the return array + init to all zeros */
    double **ret = (double **)calloc(k, sizeof(double *));
    if (ret != NULL)
    {
        for (i = 0; i < k; i++)
        {
            ret[i] = (double *)calloc(dim + 1, sizeof(double));

            /* In case of allocation failure, free the alocated array and return NULL*/
            if (ret[i] == NULL)
            {
                for (j = 0; j < i; j++)
                    free(ret[j]);
                free(ret);
                return NULL;
            }
        }

        for (i = 0; i < n; i++)
        {
            minDist = distanceVC(vectors[i], clusters[0], dim);
            minInd = 0;

            for (j = 1; j < k; j++)
            {
                currDist = distanceVC(vectors[i], clusters[j], dim);

                if (currDist < minDist)
                {
                    minDist = currDist;
                    minInd = j;
                }
            }

            ret[minInd][0] += 1; /* Increment the number of vectors in the cluster */
            for (j = 1; j <= dim; j++)
            {
                ret[minInd][j] += vectors[i][j - 1]; /* Add the vector to the cluster sum */
            }
        }
    }

    return ret;
}

double **updateClusters(double **newClusterSum, double **oldClusters, int k, int dim)
{
    int i = 0, j = 0, m = 0;
    double **newClusters = (double **)malloc(k * sizeof(double *));
    if (newClusters == NULL)
    {
        return NULL;
    }

    for (i = 0; i < k; i++)
    {
        newClusters[i] = (double *)malloc((dim + 1) * sizeof(double));
        if (newClusters[i] == NULL)
        {
            for (j = 0; j < i; j++)
                free(newClusters[j]);
            free(newClusters);
            return NULL;
        }
        m = newClusterSum[i][0];

        if (m > 0) /* Avoid division by zero */
        {
            for (j = 1; j <= dim; j++)
            {
                newClusters[i][j] = newClusterSum[i][j] / m; /* Update the cluster center */
            }
        }
        else /* Cluster is empty, preserve old cluster*/ 
        {
            for (j = 1; j <= dim; j++)
            {
                newClusters[i][j] = oldClusters[i][j];
            }
        }
        newClusters[i][0] = m;
    }

    return newClusters;
}

void print2DArray(double **arr, int rows, int cols)
{
    int i = 0, j = 0;
    for (i = 0; i < rows; i++)
    {
        printf("%.4f", arr[i][1]);
        for (j = 2; j < cols; j++)
        {
            printf(",%.4f", arr[i][j]);
        }

        printf("\n");
    }
}

void free2DArray(double **arr, int rows)
{
    int i = 0;
    if (arr != NULL)
    {
        for (i = 0; i < rows; i++)
        {
            free(arr[i]);
        }
        free(arr);
    }
}
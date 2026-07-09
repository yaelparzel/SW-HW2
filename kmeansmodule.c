#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "kmeans.h"


/*
 * Converts a Python list into a C array, each of width cols + offset. If offset is 1, the first column of each row is initialized to 0.0
 */
static double **listToArray(PyObject *pyList, int rows, int cols, int offset)
{
    int i, j;
    PyObject *row, *item;
    double **arr = (double **)malloc(rows * sizeof(double *));
    if (arr == NULL)
    {
        return NULL;
    }

    for (i = 0; i < rows; i++)
    {
        arr[i] = (double *)malloc((cols + offset) * sizeof(double));
        if (arr[i] == NULL)
        {
            free2DArray(arr, i);
            return NULL;
        }
        if (offset == 1)
        {
            arr[i][0] = 0.0;
        }

        row = PyList_GetItem(pyList, i); /* borrowed reference */
        for (j = 0; j < cols; j++)
        {
            item = PyList_GetItem(row, j); /* borrowed reference */
            arr[i][j + offset] = PyFloat_AsDouble(item);
        }
    }
    return arr;
}

/*
 * Converts a k x (d+1) C array back into a Python list of k lists of d floats, skipping column 0 (the point-count)
 */
static PyObject *clusterArrayToList(double **arr, int k, int d)
{
    int i, j;
    PyObject *outer, *inner, *value;

    outer = PyList_New(k);
    if (outer == NULL)
    {
        return NULL;
    }

    for (i = 0; i < k; i++)
    {
        inner = PyList_New(d);
        if (inner == NULL)
        {
            Py_DECREF(outer);
            return NULL;
        }

        for (j = 0; j < d; j++)
        {
            value = Py_BuildValue("d", arr[i][j + 1]);
            if (value == NULL)
            {
                Py_DECREF(inner);
                Py_DECREF(outer);
                return NULL;
            }
            PyList_SetItem(inner, j, value); /* steals reference to value */
        }
        PyList_SetItem(outer, i, inner); /* steals reference to inner */
    }
    return outer;
}


static PyObject *fit(PyObject *self, PyObject *args)
{
    PyObject *pyCentroids, *pyVectors, *result;
    int k, n, dim, maxIter;
    double eps;
    double **vectors = NULL;
    double **initCentroids = NULL;
    double **finalCentroids = NULL;

    if (!PyArg_ParseTuple(args, "OOiiiid", &pyCentroids, &pyVectors, &k, &n, &dim, &maxIter, &eps))
    {
        return NULL;
    }

    vectors = listToArray(pyVectors, n, dim, 0);
    if (vectors == NULL)
    {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    initCentroids = listToArray(pyCentroids, k, dim, 1);
    if (initCentroids == NULL)
    {
        free2DArray(vectors, n);
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    finalCentroids = run_kmeans(vectors, initCentroids, n, k, dim, maxIter, eps);
    free2DArray(vectors, n);

    if (finalCentroids == NULL)
    {
        PyErr_SetString(PyExc_RuntimeError, "An Error Has Occurred");
        return NULL;
    }

    result = clusterArrayToList(finalCentroids, k, dim);
    free2DArray(finalCentroids, k);

    return result; /* NULL if clusterArrayToList failed - error already set */
}


static PyMethodDef kmeansMethods[] = {
    {"fit",
     (PyCFunction)fit,
     METH_VARARGS,
     PyDoc_STR(
         "fit(initial_centroids, datapoints, k, n, d, iter, eps)\n\n"
         "Runs the K-means iterative refinement (HW1 logic) starting from\n"
         "initial_centroids, and returns the final centroids.\n\n"
         "Arguments:\n"
         "  initial_centroids -- list of k lists of d floats; the starting\n"
         "                       centroids, e.g. as chosen by K-means++.\n"
         "  datapoints         -- list of n lists of d floats; the data to cluster.\n"
         "  k                  -- int; number of clusters.\n"
         "  n                  -- int; number of datapoints.\n"
         "  dim                -- int; dimension of each datapoint.\n"
         "  iter               -- int; maximum number of iterations.\n"
         "  eps                -- float; convergence threshold.\n\n"
         "Returns:\n"
         "  list of k lists of dim floats -- the final centroids.")},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef kmeansmodule = {
    PyModuleDef_HEAD_INIT,
    "mykmeanssp",                          /* name of module, as imported in Python */
    "K-means C extension (fit()).", /* module docstring */
    -1,
    kmeansMethods};

PyMODINIT_FUNC PyInit_mykmeanssp(void)
{
    PyObject *m;
    m = PyModule_Create(&kmeansmodule);
    if (!m)
    {
        return NULL;
    }
    return m;
}

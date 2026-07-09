import sys
import pandas as pd
import numpy as np
import mykmeanssp as ck

MAX_ITER = 400
MIN_ITER = 1
MIN_K = 1
EXIT_ERROR = 1

def is_natural(potential_natural):
    # 3 and 3.0 are ok 3.5/abc/-3/3.00001 are invalid
    if not isinstance(potential_natural, str):
        return False
    potential_natural = potential_natural.strip()
    if not potential_natural:
        return False
    if potential_natural[0] == "-":
        return False
    if potential_natural[0] == "+":
        potential_natural = potential_natural[1:]
        if not potential_natural:
            return False
    if "." in potential_natural:
        if potential_natural.count(".") > 1:
            return False
        whole, frac = potential_natural.split(".")
        if not whole.isdigit():
            return False
        if not all(c == "0" for c in frac):
            return False
    else:
        if not potential_natural.isdigit():
            return False
    return True

def format_centroids(centroids):
    lines = []
    for c in centroids:
        lines.append(",".join("%.4f" % value for value in c))
    return "\n".join(lines)

def get_iter(iter_arg):
    if not is_natural(iter_arg):
        print("Incorrect maximum iteration!")
        return None

    max_iter = int(float(iter_arg))
    if not (MIN_ITER < max_iter < MAX_ITER):
        print("Incorrect maximum iteration!")
        return None
    
    return max_iter

def get_eps(eps_arg):
    try:
        eps = float(eps_arg)
        if eps >= 0:
            return eps
        print("Incorrect epsilon!")
    except Exception:
        print("Incorrect epsilon!")
    
    return None

def read_csv_files(file1, file2):
    try:
        df1 = pd.read_csv(file1, header=None)
        df2 = pd.read_csv(file2, header=None)
        
        df1.rename(columns={0: 'key'}, inplace=True)
        df2.rename(columns={0: 'key'}, inplace=True)

        merged_df = pd.merge(df1, df2, on='key', how='inner')

        merged_df.sort_values(by='key', ascending=True, inplace=True) 
        return merged_df       
    except Exception:
        print("An Error Has Occurred")
    return None

def init_centroids(points, k, n):
    np.random.seed(1234)
    
    chosen_indices = [np.random.choice(n)] 
    centroids = [points[chosen_indices[0]]]
    
    for _ in range(1, k): 
        distances = np.sqrt(((points[:, np.newaxis, :] - np.array(centroids)) ** 2).sum(axis=2)) 
        
        min_distances = distances.min(axis=1) 
        
        sum_distances = min_distances.sum()
        if sum_distances == 0:
            probabilities = np.ones(n) / n
        else:
            probabilities = min_distances / sum_distances 
            
        next_index = np.random.choice(n, p=probabilities) 
        
        chosen_indices.append(next_index)
        centroids.append(points[next_index])

    return np.array(centroids), np.array(chosen_indices)


def main():
    args = sys.argv[1:]

    if len(args) == 5:
        k_arg, iter_arg, eps_arg, file1, file2 = args[0], args[1], args[2], args[3], args[4]
        if not is_natural(k_arg):
            print("Incorrect number of clusters!")
            sys.exit(EXIT_ERROR)
        k = int(float(k_arg))

    elif len(args) == 4:
        k, iter_arg, eps_arg, file1, file2 = 3, args[0], args[1], args[2], args[3]
    else:
        print("An Error Has Occurred")
        sys.exit(EXIT_ERROR)
    
    iter = get_iter(iter_arg)
    eps = get_eps(eps_arg)
    if iter is None or eps is None:
        sys.exit(EXIT_ERROR)

    # inner join + sort by key
    df = read_csv_files(file1, file2)
    if df is None:
        sys.exit(EXIT_ERROR)

    indices = df['key'].to_numpy()
    points_df = df.drop(columns=['key'])
    points = points_df.to_numpy().astype(float)
    n = len(points)
    dim = points.shape[1]
    
    if n == 0:
        print("An Error Has Occurred")
        sys.exit(EXIT_ERROR)

    if not (MIN_K < k < n):
        print("Incorrect number of clusters!")
        sys.exit(EXIT_ERROR)

    try:
        centroids, chosen_indices = init_centroids(points, k, n)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(EXIT_ERROR)

    # print chosen indices
    print(",".join(str(int(i)) for i in indices[chosen_indices]))

    # run kmeans C extension
    result = ck.fit(centroids.tolist(), points.tolist(), k, n, dim, iter, eps)

    print(format_centroids(result))


if __name__ == "__main__":
    main()
import numpy as np

# taken from https://github.com/thubregtsen/qhack/blob/master/paper/src/datasets.py
# Hubregtsen, T., Wierichs, D., Gil-Fuster, E., Derks, P. J. H., Faehrmann, P. K., & Meyer, J. J. (2022). Training quantum embedding kernels on near-term quantum computers. Physical Review A, 106(4), 042431.

def checkerboard(num_train, num_test, num_grid_col=4, num_grid_row=4):
    if num_train%2:
        raise ValueError(f"This method wants to create a balanced dataset but received"
                f"odd num_train={num_train}.")
    if num_test%2:
        raise ValueError(f"This method wants to create a balanced dataset but received"
                f"odd num_test={num_test}.")
    num_total = num_train + num_test
    max_samples = num_grid_row * num_grid_col * 40
    if num_total>max_samples:
        raise ValueError(f"Due to intricate legacy reasons, the number of samples"
                f"may not exceed {max_samples}. Received {num_total}.")
    # creating negative (-1) and positive (+1) samples
    negatives = []
    positives = []
    for i in range(num_grid_col):
        for j in range(num_grid_row):
            data = (np.random.random((40,2))-0.5)
            data[:,0] = (data[:,0]+2*i+1)/(2*num_grid_col)
            data[:,1] = (data[:,1]+2*j+1)/(2*num_grid_row)
            if i%2==j%2:
                negatives.append(data)
            else:
                positives.append(data)
    negative = np.vstack(negatives)
    positive = np.vstack(positives)

    # split the data
    np.random.shuffle(negative)
    np.random.shuffle(positive)

    X_train = np.vstack([negative[:num_train//2], positive[:num_train//2]])
    y_train = np.hstack([-np.ones((num_train//2)), np.ones((num_train//2))])
    X_test = np.vstack([negative[num_train//2:num_total//2], positive[num_train//2:num_total//2]])
    y_test = np.hstack([-np.ones((num_test//2)), np.ones((num_test//2))])

    return X_train, y_train, X_test, y_test
import numpy as np
import sklearn
from scipy.linalg import khatri_rao
from itertools import combinations
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

# You are allowed to import any submodules of sklearn that learn linear models e.g. sklearn.svm etc
# You are not allowed to use other libraries such as keras, tensorflow etc
# You are not allowed to use any scipy routine other than khatri_rao

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_fit, my_map, my_decode etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here
# For example, functions to calculate next coordinate or step length

################################
# Non Editable Region Starting #
################################
def my_fit( X_train, y_train ):
################################
#  Non Editable Region Ending  #
################################

	# Use this method to train your models using training CRPs
	# X_train has 8 columns containing the challenge bits
	# y_train contains the values for responses
	
	# THE RETURNED MODEL SHOULD BE ONE VECTOR AND ONE BIAS TERM
	# If you do not wish to use a bias term, set it to 0
    # 1) Map features
    Xf = my_map(X_train)

    # 2) Train LinearSVC with squared-hinge loss
    
    svc = LinearSVC(penalty='l2', loss='squared_hinge', C=1.0, tol=1e-4, max_iter=10000)
    svc.fit(Xf, y_train)
    w_svc = svc.coef_.ravel()
    b_svc = svc.intercept_[0]

    # 3) Train LogisticRegression
    
    lr = LogisticRegression(penalty='l2', C=1.0, tol=1e-4, solver='lbfgs', max_iter=10000)
    lr.fit(Xf, y_train)
    w_lr = lr.coef_.ravel()
    b_lr = lr.intercept_[0]

    
    return w_svc, b_svc
	# return w, b


################################
# Non Editable Region Starting #
################################
def my_map( X ):
################################
#  Non Editable Region Ending  #
################################

# Use this method to create features.
# It is likely that my_fit will internally call my_map to create features for train points
    n_samples, n_features = X.shape
    assert n_features == 8, "Expected 8 input features."

    # 1) signed bits d_i = 1 - 2*c_i
    d = (1 - 2 * X).astype(int)  # shape (n_samples,8)

    # 2) phi_i = d_i * d_{i+1} * ... * d_7
    phi = np.empty((n_samples, 8), dtype=int)
    for i in range(8):
        prod = d[:, i].copy()
        for j in range(i+1, 8):
            prod *= d[:, j]
        phi[:, i] = prod

    blocks = []
    # a) degree-1 features: d0..d7
    blocks.append(d)
    # b) cumulative features: phi0..phi7
    blocks.append(phi)


    # c) all pairwise products d_i d_j for i<j  --> 28 features

    comb2 = list(combinations(range(8), 2))
    mat2 = np.empty((n_samples, len(comb2)), dtype=int)
    for idx, (i, j) in enumerate(comb2):
        mat2[:, idx] = d[:, i] * d[:, j]
    blocks.append(mat2)

    # d) specified higher-order contiguous products:
    # 4 triplets: d0d1d2, d1d2d3, d2d3d4, d3d4d5, d4d5d6
    mat3 = np.empty((n_samples, 5), dtype=int)
    for idx, start in enumerate(range(0, 5)):
        mat3[:, idx] = d[:, start] * d[:, start+1] * d[:, start+2]
    blocks.append(mat3)

    # 4 quadruplets: d0d1d2d3, d1d2d3d4, d2d3d4d5, d3d4d5d6
    mat4 = np.empty((n_samples, 4), dtype=int)
    for idx, start in enumerate(range(0, 4)):
        prod = np.ones(n_samples, dtype=int)
        for k in range(4):
            prod *= d[:, start+k]
        mat4[:, idx] = prod
    blocks.append(mat4)

    # 3 quintuplets: d0d1d2d3d4, d1d2d3d4d5, d2d3d4d5d6
    mat5 = np.empty((n_samples, 3), dtype=int)
    for idx, start in enumerate(range(0, 3)):
        prod = np.ones(n_samples, dtype=int)
        for k in range(5):
            prod *= d[:, start+k]
        mat5[:, idx] = prod
    blocks.append(mat5)

    # 2 sextuplets: d0d1d2d3d4d5, d1d2d3d4d5d6
    mat6 = np.empty((n_samples, 2), dtype=int)
    for idx, start in enumerate(range(0, 2)):
        prod = np.ones(n_samples, dtype=int)
        for k in range(6):
            prod *= d[:, start+k]
        mat6[:, idx] = prod
    blocks.append(mat6)

    # 1 septuplet: d0d1d2d3d4d5d6
    mat7 = np.empty((n_samples, 1), dtype=int)
    prod = np.ones(n_samples, dtype=int)
    for k in range(7):
        prod *= d[:, k]
    mat7[:, 0] = prod
    blocks.append(mat7)

    # Concatenate all blocks
    feat = np.hstack(blocks)
    return feat
	

################################
# Non Editable Region Starting #
################################
def my_decode( w ):
################################
#  Non Editable Region Ending  #
################################

    # Extract weights (w[0] to w[63]) and bias (w[64])
    w_vec = np.array(w[:64], dtype=np.float64)
    b = np.float64(w[64])
    
    # Recursively compute α and β
    alpha = np.zeros(64, dtype=np.float64)
    beta = np.zeros(64, dtype=np.float64)
    alpha[0] = w_vec[0]
    for i in range(1, 64):
        beta[i-1] = w_vec[i] - alpha[i]
        alpha[i] = w_vec[i] - beta[i-1]
    beta[63] = b
    
    # Initialize delays with non-negativity
    p = np.zeros(64, dtype=np.float64)
    q = np.zeros(64, dtype=np.float64)
    r = np.zeros(64, dtype=np.float64)
    s = np.zeros(64, dtype=np.float64)
    
    for i in range(64):
        # Compute q_i and r_i to enforce non-negativity
        q[i] = max(0.0, -(alpha[i] + beta[i]))  # Absorb negativity in p_i
        r[i] = max(0.0, alpha[i] - beta[i])      # Absorb negativity in s_i
        
        # Compute p_i and s_i
        p[i] = alpha[i] + beta[i] + q[i]
        s[i] = r[i] - (alpha[i] - beta[i])
    
    return p, q, r, s
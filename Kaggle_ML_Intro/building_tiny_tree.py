# building a tiny decision tree 
import numpy as np 
print('========================================')
# process: [bedrooms, square_ft] => price 

# np array: stores data in contiguous memory and only holds a single fixed data type 
# X = features (input) = what we KNOW about the house 
X = np.array([ 
    [3, 1000], # House 1 
    [4, 1500],
    [2, 800],
    [4, 2000], 
    [3, 1200] # House 5
])

# y = (target) what you're trying ot predict, the target variable, outcome or response variable 
# so in this situation y is the prices we're trying to predict
# historical prices for the houses we have 
y = np.array([200000, 300000, 150000, 350000, 220000])
print('1. unsorted prices: {y}')

def calculate_mse(y): 
    # average price = roughly 244,000
    mean = np.mean(y)   # how spread out are the prices? 
    return np.mean(((y-mean) ** 2))   # how far is each price from the average?   

# test it 
print(f'3. MSE of all prices: {calculate_mse(y)}') # my output: 514,400,00

# trying a split 
def try_split(feature, threshold): 
    # split data and calculate how pure groups are 

    # finding which houses go left or right 
    # X[:, 0] get all rows of column 1 
    # so left_mask in this is all rows of the feature column 
    left_mask = X[:, feature] < threshold 
    # if you're in the left mask you can't be counted in the right mask 
    right_mask = ~left_mask

    # Get prices in each group, doing boolean indexing like y[left_mask] creates a copy not a view
    left_prices = y[left_mask] 
    right_prices = y[right_mask]

    # Calculate purity of each group 
    left_mse = calculate_mse(left_prices) 
    right_mse = calculate_mse(right_prices)

    # weighted average mse (weighted by group size) 
    # total house prices average weighted by their contributions / total houses 
    total_mse = (len(left_prices) * left_mse + len(right_prices) * right_mse) / len(y) 

    return total_mse 

# try splitting on bedrooms at 3.5 
print(f"5. MSE when split on bedrooms > 3.5: {try_split(0, 3.5)}")

# try splitting on sqft at 1200 
print(f'5b. MSE when split on sqft > 1200: {try_split(1, 1200)}')

def find_best_split(X,y): 
    # find best split point: 

    # the initial "best" value when searching for the minimum
    best_mse = float('inf') 
    best_feature = None 
    best_threshold = None 

    # for each feature 
    for feature in range(X.shape[1]): 
        # try each possible threshold 
        for threshold in np.unique(X[:, feature]): 
            mse = try_split(feature, threshold)
            if mse < best_mse: 
                best_mse = mse 
                best_feature = feature 
                best_threshold = threshold 
    return best_feature, best_threshold, best_mse 

best_feature, best_threshold, best_mse = find_best_split(X,y) 
print(f"Best split: Feature {best_feature}, threshold {best_threshold}")
print(f"MSE after split: {best_mse}")





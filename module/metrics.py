import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from .evaluate import accuracy_error
from .model import NearestNeighbor, KNearestNeighborClassifier

class KNNImputer:
    """
    Class yang digunakan untuk mengatasi data NULL dengan memanfaatkan algoritma Nearest Neighbor.
    
    Parameter
    ---------
    n_neighbor : int
        Mengirim parameter pada class Nearest Neighbor untuk mencari tetangga terdekat.
    
    weight : int
        Berfungsi untuk menginputasi data.
    
    """
    def __init__(self, n_neighbor, weight='distance'):
        self.n_neighbor = n_neighbor
        self.weight = weight
    
    def fit(self, X):
        """
        Parameter
        ----------
        X : array
            Berfungsi untuk memasukan data ke imputer.
        
        Return
        ----------
        object : class
            Mengembalikan object Class dari diri sendiri.
        """
        if isinstance(X, pd.DataFrame):
            self.X_columns = X.columns
            self.data = X.values
        else:
            self.X_columns = None
            self.data = np.array(X)
        
        self.feature_mean = np.nanmean(self.data, axis=0)
        
        return self
    
    def _get_weight(self, dist):
        valid_weight = ['distance', 'uniform', 'callable']
        
        if self.weight == 'uniform':
            return np.ones(len(dist))
        elif self.weight == 'distance':
            dist = 1 / (dist + 1e-5)
            return dist / sum(dist)
        elif callable(self.weight):
            return self.weight(dist)
        else:
            raise ValueError(f'Weight paramater harus {valid_weight}, mendapatkan {self.weight}')
    
    
    def transform(self, X):
        """
        Parameter
        ---------
        X : array atau DataFrame
            Digunakan untuk melakukan imputasi.

        Return
        --------
        result : DataFrame atau array
            Hasil Imputasi yang telah dilakukan akan mengembalikan array atau Dataframe sesuai dengan data yang dimasukkan.
        
        """
        if isinstance(X, pd.DataFrame):
            X_columns = X.columns
            data = X.values
        else:
            data = np.array(X)
            X_columns = None
            
        missing_mask = np.where(np.isnan(data).any(axis=1))[0]
        valid_mask = np.where((~np.isnan(data)).all(axis=1))[0]
        
       
        traning_data = data[valid_mask]

        nn = NearestNeighbor(n_neighbor=self.n_neighbor)
        
        for i in missing_mask:
            current = data[i]
            missing_col = np.where(np.isnan(current))[0]
            valid_col = np.where(~np.isnan(current))[0]
            
            
            if len(valid_col) == 0:
                self.data[i] = self.feature_mean
                continue
        
            
            nn.fit(traning_data[:, valid_col])
            idx_neighbors, dist = nn.kneighbors([current[valid_col]])
            idx_neighbors = idx_neighbors.squeeze()
            dist = dist.squeeze()
            neighbors = traning_data[idx_neighbors]
            
            weights = self._get_weight(dist)
                                
            self.data[i, missing_col] = np.average(neighbors[:, missing_col], axis=0, weights=weights)
    
        result = pd.DataFrame(self.data, columns=X_columns) if X_columns is not None else np.array(self.data)
        
        return result     
    
    
    def fit_transform(self, X):
        """
        Melakukan Fitting dan Transformasi Data Sekaligus
        
        Parameter
        --------
        X : array atau Dataframe
            Digunakan untuk memasukkan dan mengtransformasi data.
        
        Return
        --------
        result : DataFrame atau array
            Hasil Imputasi yang telah dilakukan akan mengembalikan array atau Dataframe sesuai dengan data yang di masukkan.
        
        """
        return self.fit(X).transform(X)
    
def LabelEncoding(X, order=None):
    """
    Fungsi yang digunakan untuk Label Encoding.

    Parameter
    ---------
    X : Series
        Data yang digunakan untuk melakukan Label Encoding.
    
    order : array
        Berfungsi untuk mengurutkan Label pada saat melakukan Label Encoding.
    
    Return
    -------
    hasil : array
        Mengembalikan array yang berisi dengan hasil Encoding Series, dict untuk encoding data, dan dict untuk decoding data.
    
    
    """
    if isinstance(X, pd.DataFrame):
        raise ValueError('X Parameter harus dalam bentuk pd.Series')
    
    encode = {label: i for i, label in enumerate(np.unique(X) if order is None else order)}
    decode = {i: label for label, i in encode.items()}
    
    X_encoded = X.apply(lambda x: encode[x] if x in encode else x)
    
    return (X_encoded, encode, decode)

def mad_score(X, ascending=True):
    """
    Menghitung Mean Absolute Difference (MAD) pada masing masing kolom
    
    Parameter
    ----------
    X : array atau DataFrame
        Data yang digunakan untuk mengitung MAD.
    
    ascending : bool
        Berfungsi untuk mengurutkan MAD berdasarkan Hasil MAD, 'True' berurutan dari nilai kecil sampai besar, 'False' berurutan dari nilai besar sampai kecil.
    
    Return
    ---------
    hasil : Dataframe atau array
        Hasil dari nilai MAD pada setiap kolom.
    """
    return (np.sum(np.abs(X - np.mean(X, axis=0)), axis=0) / len(X)).sort_values(ascending=ascending)

class StandardScaler:
    """
    Digunakan untuk melakukan standarisasi data dengan metode Standar Scaler.
    
    Parameters
    ---------
    X : array atau DataFrame
        Data yang akan distandarisasi.

    Return
    ---------
    X : array atau DataFrame
        Data yang sudah distandarisasi menggunakan StandardScaler

    
    """
    def __init__(self):
        self.mean = None
        self.std = None
    
    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
    
    def transform(self, X):
        return (X - self.mean) / self.std
    
class MinMaxScaler:
    def __init__(self):
        self.max = None
        self.min = None
    
    def fit(self, X):
        self.max = np.max(X, axis=0)
        self.min = np.min(X, axis=0)

    def transform(self, X):
        return (X - self.min) / (self.max - self.min)

def PolarTransformation(x, y):
    r = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    return np.column_stack((r, theta))

class HilbertCurve:
    def __init__(self, order):
        self.order = order
        self.max_val = (1 << (2 ** self.order)) -1

    def _xy_to_hilbert(self, x, y):
        n = 0
        point = (x, y)

        

        for s in range(self.order - 1, 1, -1):
            quandrant_size = -1 << s

            rx = 1 if (x & quandrant_size) else 0
            ry = 1 if (y & quandrant_size) else 0

            n += quandrant_size * quandrant_size * ((3 * rx) ^ ry)

            point = self._rotate(n, rx, ry, point, quandrant_size)
        
        return n

    def _rotate(self, n, rx, ry, point, quandrant_size):
        x, y = point
        if ry == 0:
            
            if rx == 1:
                point = (quandrant_size - y - 1, quandrant_size - x - 1)
            
            point = (y, x)

        return point


    def tranform(self, x, y):
        max_coord = (1 << self.order) - 1

        if isinstance(x, (int, np.integer)) and isinstance(y, (int, np.integer)):
            x_scaled = min(x, max(0, max_coord))
            y_scaled = min(y, max(0, max_coord))
        else:
            x_norm = min(1.0, max(x, 0.0))
            y_norm = min(1.0, max(y, 0.0))
            x_scaled = int(x_norm * max_coord)
            y_scaled = int(y_norm * max_coord)

        return self._xy_to_hilbert(x_scaled, y_scaled)
    
    def batch_transform(self, x, y):
        return np.array([self.tranform(x1, y1) for x1, y1 in zip(x, y)])

class RBFTransformer:
    def __init__(self, n_center=None, random_state=None, gamma=1.0):
        self.n_center = n_center
        self.random_state = random_state
        self.gamma = gamma
    
    def fit_transform(self, X, landmarks=None):
        n, m = X.shape
        
        np.random.seed(self.random_state)


        if isinstance(X, pd.DataFrame):
            X_names = X.columns
        else:
            X_names = None

        X = np.asarray(X)

        self.n_center = min(self.n_center, m)

        if landmarks is None or n > self.n_center:
            indeces = np.random.choice(n, self.n_center)
            landmarks = X[indeces]
        else:
            landmarks = X

        n_landmarks = len(landmarks)
        X_rbf = np.zeros((n, n_landmarks))
        for i, landmark in enumerate(landmarks):
            sq_dist = np.sum((X - landmark), axis=1)
            X_rbf[:, i] = np.log(np.exp(-self.gamma * sq_dist))

        if X_names is not None:
            X_rbf = pd.DataFrame(X_rbf)
        return X_rbf


        
def StratisfiedKFolds(X, y, n_split, shuffle=False, random_state=None):
    np.random.seed(random_state)
    
    unique_cls = np.unique(y)
    cls_indeces = [np.where(y == cls) for cls in unique_cls]
    
    if shuffle:
        for cls in cls_indeces:
            np.random.shuffle(cls)
            
    folds = [[] for _ in range(n_split)]
    
    for idx in cls_indeces:
        folds_size = np.full(n_split, len(idx) // 2, dtype=int)
        
        remainder = len(idx) % n_split
        if remainder > 0:
            folds_size[:remainder] += 1
        
        start_idx = 0
        for i in range(n_split):
            end_idx = start_idx + folds_size[i]
            folds[i].extend(cls_indeces[start_idx:end_idx])
            start_idx = end_idx
    
    split = []
    
    for i in range(n_split):
        test = folds[i]
        train = np.array([folds[j] for j in range(n_split) if i != j])
        split.append((train, test))
    
    return split

def one_hot_encode(y):
    n_label = len(np.unique(y))
    matrix = np.zeros(len(y), n_label)
    matrix[np.arange(len(y)), y]
    return matrix

def RobustScaler(X, quantile_range=(0.25, 0.75)):
    quantile_low, quantile_high = quantile_range
    q3 = np.quantile(X, quantile_high)
    q1 = np.quantile(X, quantile_low)
    iqr = q3 - q1
    high = q3 + iqr * 1.5
    low = q1 - iqr * 1.5
    winsorhigh = np.percentile(X, 0.75)
    winsorlow = np.percentile(X, 0.25)
    
    return X.apply(lambda x: winsorhigh if x > high else winsorlow if x < low else x)
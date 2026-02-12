import numpy as np

class NearestNeighbor:
    """
    Digunakan untuk pencarian dengan tetangga data terdekat berdasarkan data yang dimasukkan.
    
    Parameter
    ---------
    n_neighbor : int
        Jumlah data tetangga yang dekat.
    
    method : str (default: 'auto')
        Metode yang digunakan untuk mencari tetangga 
        Jika nilai 'auto', metode akan berubah berdasarkan data yang akan di masukkan sesuai dengan metode yang ada.
        
    
    metrics : str (default: 'minkowski')
        Berfungsi untuk memilih metode menghitung jarak yang akan digunakan
        Metode-metode yang tersedia ['manhattan', 'euclidean', 'minkowski', 'chebyshev']
    
    leaf_node : int (default: 30)
        Mengisi jumlah data yang dapat disimpan pada leaf node pada 'kd_tree' dan 'ball_tree'
    
    p : int (default: 2)
        Hanya berlaku saat menggunakan metode minkowski.
        Jika bernilai 1 akan mengubah metrics menjadi 'manhattan'.
        Jika bernilai 2 akan mengubah metrics menjadi 'euclidean'.
    
    regularization : int
        Digunakan untuk melakukan regularisasi pada data.
    """
    def __init__(self, n_neighbor, method='auto', metrics='minkowski', leaf_node=30, p=2, regularization=1e-5):
        
        valid_method = ['auto', 'kd_tree', 'ball_tree', 'brute']
        
        if method not in valid_method:
            raise ValueError(f'Parameter Metode harus diisi {valid_method}, mendapatkan {method}')
        
        self.n_neighbor = n_neighbor
        self.method = method
        self.metrics = metrics
        self.leaf_node = leaf_node
        self.p = p
        self.tree = None
        self.cls_mean = {}
        self.cls_cov_inv = {}
        self.cov_inv = None
        self.regularization = regularization

    def fit(self, X, y=None):
        """
        Memasukkan data pada model Nearest Neighbor
        
        Parameter
        ---------
        X : DataFrame atau array
            Memasukkan data dan mengatur metode yang akan digunakan jika metode bernilai 'auto'.
        
        Return
        --------
        hasil :
            self : obj
                Mengembalikan objek dari diri sendiri.
        """
        self.X = np.asarray(X)
        self.y = y if y is None else np.array(y)

        n, m = self.X.shape
        
        if self.method == 'auto':
            if n > 100:
                self.method = 'kd_tree'
            elif m > 20:
                self.method = 'ball_tree'
            else:
                self.method = 'brute'
        
        if self.method == 'kd_tree':
            self.tree = self._kd_tree(self.X, np.arange(len(self.X)))
        elif self.method == 'ball_tree':
            self.tree = self._ball_tree(self.X, np.arange(len(self.X)))

        if self.y is not None:
            unique_cls = np.unique(self.y)

            for cls in unique_cls:
                X_cls = self.X[self.y == cls]

                n_sample = X_cls.shape[0]

                self.cls_mean[cls] = np.mean(X_cls, axis=0)
                
                X_centered = X_cls - self.cls_mean[cls]

                cov_matrix = X_centered.T.dot(X_centered) / n_sample - 1

                cov_matrix += self.regularization * np.eye(m)

                self.cls_cov_inv[cls] = cov_matrix

        X_centered = self.X - np.mean(self.X, axis=0)
        cov_matrix = X_centered.T.dot(X_centered) / n - 1
        cov_matrix += self.regularization * np.eye(m)

        try:
            self.cov_inv = np.linalg.inv(cov_matrix)
        except:
            self.cov_inv = np.linalg.pinv(cov_matrix)

        return self
    
    def _distance(self, p, q, axis=None, cls=None):
        if axis is None:
            axis = 1 if q.ndim > 1 else 0
        
        diff = p - q

        valid_metrics = ['manhattan', 'euclidean', 'minkowski', 'chebyshev', 'mahalanobis']
        
        if self.metrics == 'manhattan':
            return np.sum(np.abs(diff), axis=axis)
        elif self.metrics == 'euclidean':
            return np.sqrt(np.sum((diff) ** 2, axis=axis))
        elif self.metrics == 'minkowski':
            return np.power(np.sum(np.abs(diff) ** self.p, axis=axis), 1/self.p)
        elif self.metrics == 'chebyshev':
            return np.max(np.abs(diff), axis=axis)
        elif self.metrics == 'mahalanobis':
            if self.cov_inv is None:
                return np.sqrt(np.sum((diff) ** 2, axis=axis))
            else:
                if cls is None:
                    pass

        else:
            raise ValueError(f'Distance Metrics tidak diketahui mendapatkan {self.metrics}, gunakan {valid_metrics}')
    
    def _kd_tree(self, points, index, depth = 0):
        n, m = points.shape
        if n < self.leaf_node:
            return {'leaf': True, 'data': points, 'index': index}
        
        axis = depth % m
        idx = points[:, axis].argsort()
        points = points[idx]
        idx = idx[idx]
        median_idx = n // 2
        
        return {
            'leaf': False,
            'point': points[median_idx],
            'axis': axis,
            'left': self._kd_tree(points[:median_idx], index[:median_idx], depth + 1),
            'right': self._kd_tree(points[median_idx + 1:], index[median_idx + 1:], depth + 1)
        }
        
    def _ball_tree(self, points, index):
        n, m = points.shape
        if n < self.leaf_node:
            return {'leaf': True, 'data': points, 'index': index}
        
        centroid = np.mean(points, axis=0)
        radius = self._distance(centroid, points)
        idx = radius.argsort()
        radius = radius[idx]
        points = points[idx]
        idx = idx[idx]
        median_idx = n // 2
        
        return {
            'leaf': False,
            'centroid': centroid,
            'radius': radius[median_idx],
            'left': self._ball_tree(points[:median_idx], index[:median_idx]),
            'right': self._ball_tree(points[median_idx + 1:], index[median_idx + 1:])
        }
    
    def _query_kd_tree(self, node, query):
        if node['leaf']:
            dist = self._distance(query, node['data'])
            return node['index'], dist

        axis = node['axis']
        dist_to_point = self._distance(query[axis], node['point'][axis])
        first, second = ('left', 'right') if dist_to_point < node['point'][axis] else ('right', 'left')
        
        nearest_idx, nearest_dist = self._query_kd_tree(node[first], query)
        
        if len(nearest_idx) < self.n_neighbor or (dist_to_point - node['point'][axis]) < np.max(nearest_dist) if len(nearest_dist) > 0 else True:
            other_idx, other_dist = self._query_kd_tree(node[second], query)
            
            combined_idx = np.concatenate((nearest_idx, other_idx))
            combined_dist = np.concatenate((nearest_dist, other_dist))
            
            idx = combined_dist.argpartition(self.n_neighbor)[:self.n_neighbor]
            nearest_idx = combined_idx[idx]
            nearest_dist = combined_dist[idx]
        
        return nearest_idx, nearest_dist

    def _query_ball_tree(self, node, query):
        if node['leaf']:
            dist = self._distance(query, node['data'])
            return node['index'], dist

        dist_to_centroid = self._distance(query, node['centroid'])
        first, second = ('left', 'right') if dist_to_centroid < node['radius'] else ('right', 'left')
        
        nearest_idx, nearest_dist = self._query_ball_tree(node[first], query)
        
        if len(nearest_idx) < self.n_neighbor or (dist_to_centroid - node['radius']) < np.max(nearest_dist) if len(nearest_dist) > 0 else True:
            other_idx, other_dist = self._query_ball_tree(node[second], query)
            
            combined_idx = np.concatenate((nearest_idx, other_idx))
            combined_dist = np.concatenate((nearest_dist, other_dist))
            
            idx = combined_dist.argpartition(self.n_neighbor)[:self.n_neighbor]
            nearest_idx = combined_idx[idx]
            nearest_dist = combined_dist[idx]
        
        return nearest_idx, nearest_dist
    
    def kneighbors(self, X, return_distance=True):
        """
        Mencari index Tetangga Terdekat parameter X
        
        Parameter
        ---------
        X : array, DataFrame, Series
            untuk mencari index dan jarak tentangga dari masing masing baris Data
    
        return_distance : bool (default: True)
            untuk mengembalikan jarak dari tetangga
        
        Return
        --------
        hasil : array
            index : array
                akan mengembalikan Hasil Index dari pencarian KNN
            
            distance : array
                akan mengembalikan Hasil Jarak dari pencarian KNN bila parameter return_distance di set True
        
        """
        X = np.asarray(X)
        
        result = np.array([self._nearest_neighbor(x) for x in X])

        idx, neighbor = result[:, 0].astype(int), result[:, 1]
        
        return (idx, neighbor) if return_distance else idx
        
    def _nearest_neighbor(self, x):
        idx, dist = None, None
        if self.method == 'brute':
            dist = self._distance(x, self.X)
            idx = dist.argpartition(self.n_neighbor)[:self.n_neighbor]
            dist = dist[idx]
        elif self.method == 'kd_tree':
            idx, dist = self._query_kd_tree(self.tree, x)
        elif self.method == 'ball_tree':
            idx, dist = self._query_ball_tree(self.tree, x)
        
        return idx, dist

class KNearestNeighborClassifier(NearestNeighbor):
    """
    Digunakan untuk melakukan prediksi dengan mencari tetangga data terdekat berdasarkan data yang dimasukkan.
    
    Parameter
    ---------
    n_neighbor : int
        Jumlah data tetangga yang dekat.
    
    method : str (default: 'auto')
        Metode yang digunakan untuk mencari tetangga 
        Jika nilai 'auto', metode akan berubah berdasarkan data yang akan di masukkan sesuai dengan metode yang ada.
        
    
    metrics : str (default: 'minkowski')
        Berfungsi untuk memilih metode menghitung jarak yang akan digunakan
        Metode-metode yang tersedia ['manhattan', 'euclidean', 'minkowski', 'chebyshev']
    
    leaf_node : int (default: 30)
        Mengisi jumlah data yang dapat disimpan pada leaf node pada 'kd_tree' dan 'ball_tree'
    
    p : int (default: 2)
        Hanya berlaku saat menggunakan metode minkowski.
        Jika bernilai 1 akan mengubah metrics menjadi 'manhattan'.
        Jika bernilai 2 akan mengubah metrics menjadi 'euclidean'.
        
    weights: str (default:'uniform)
        Mengkonfigurasi metode yang ingin digunakan untuk menghitung jarak.
        
    threshold : float (default: 0.6)
        Digunakan untuk melakukan voting atau pemilihan predikai.
    
    """
    
    def __init__(self, n_neighbor, method='auto', metrics='minkowski', leaf_node=30, p=2, weights='uniform', threshold=0.6):
        super().__init__(n_neighbor, method, metrics, leaf_node, p)
        self.weights = weights
        self.threshold = threshold
    
    def fit(self, X, y):
        super().fit(X)
        self.y = np.asarray(y)

        return self

    def _get_weights(self, distance):
        valid_weights = ['uniform', 'squared-distance', 'distance', 'callable']
        if self.weights == 'uniform':
            return np.ones(len(distance))
        elif self.weights == 'squared-distance':
            dist = distance + 1e-6
            return 1 / dist ** 2
        elif self.weights == 'distance':
            dist = distance + 1e-6
            return 1 / dist 
        elif callable(self.weights):
            return self.weights(distance)
        else:
            raise ValueError(f"Parameter Weight harus diisi dengan {valid_weights}, mendapatkan {self.weights}")
    
    def predict(self, X):
        X = np.asarray(X)
        
        idx, distances = super().kneighbors(X)
        
        labels = self.y[idx]
        
        return np.array([self._votes(label, distance) for label, distance in zip(labels, distances)])
 
    def _votes(self, y, dist):
        classes, counts = np.unique(y, return_counts=True)
        
        if len(classes) == 0:
            return classes[0]
        elif (counts.max() / self.n_neighbor) > self.threshold:
            return classes[counts.argmax()]
        
        weights = self._get_weights(dist)
        
        result = {}
        
        for label, weight in zip(y, weights):
            result[label] = result.get(label, 0) + weight

        value = [x for x in result.values()]
        
        return classes[np.where(value == np.max(value))[0][0]]
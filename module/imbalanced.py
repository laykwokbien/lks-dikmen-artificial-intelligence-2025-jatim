from .model import NearestNeighbor
import pandas as pd
import numpy as np

class Undersample:
    """
    Class yang digunakan untuk mengatasi Data Imbalanced dengan menghapus data yang memiliki label minoritas.
    
    Parameter
    ---------
    random_state : int (default: None)
        Membuat randomisasi data dengan nilai yang tetap berdasarkan seed yang ditentukan.
    
    strategy : str (default: Auto)
        Digunakan untuk mengatur tingkah laku dalam mengatasi Imbalanced Data.
    
    beta : float atau int (default: 1.0)
        Untuk mengkonfigurasi berapa banyak jumlah data yang akan dihapus.
    """
    def __init__(self, random_state=None, strategy = 'auto', beta=1.0):
        self.random_gen = np.random.RandomState(random_state)
        self.beta = beta
        self.strategy = strategy
    
    def fit_undersampled(self, X, y):
        """
        Memasukan data dan mengimplementasikan teknik undersampling pada data.
        
        Parameter
        ---------
        X : array atau DataFrame
            Data yang berisi dengan fitur.
        
        y : array, Series atau DataFrame
            Data yang berisi dengan target prediksi dari data tersebut.
                
        Return
        --------
        hasil : array
            X_resampled : Dataframe atau array
                Mengembalikan hasil dari undersampling fitur data.
            y_resampled : Series atau array
                Mengembalikan hasil dari undersampling target data.
        """
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
            X_names = X.columns
        else:
            X_arr = np.array(X)
            X_names = None

        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        
        if isinstance(y, pd.Series):
            y_arr = y.values
            y_name = y.name
        else:
            y_arr = np.array(y)
            y_name = None
        
        unique_cls, cls_count = np.unique(y_arr, return_counts=True)
        
        minority_cls = unique_cls[cls_count.argmin()]
        n_minority = cls_count.min()
        
        strategy = ['auto', 'not minority', 'majority']
        
        if self.strategy == 'not minority' or self.strategy == 'auto':
            undersampled_cls = [cls for cls in unique_cls if cls != minority_cls]
        elif self.strategy == 'majority':
            majority_cls = unique_cls[cls_count.argmax()]
            undersampled_cls = [majority_cls]
        else:
            raise ValueError(f'Strategy Paramater harus {strategy}, mendapatkan {self.strategy}')

        for label_name in undersampled_cls:
            majority_idx = np.where(y_arr == label_name)[0]
            n_majority = len(majority_idx)
            
            n_undersample = int((n_majority - n_minority) * self.beta)
            
            idx = self.random_gen.choice(len(majority_idx), n_undersample, replace=False)
            X_arr = np.delete(X_arr, majority_idx[idx], axis=0)
            y_arr = np.delete(y_arr, majority_idx[idx], axis=0)
        
        if X_names is not None:
            X_resampled = pd.DataFrame(X_arr, columns=X_names)
        else:
            X_resampled = X_arr
        
        if y_name is not None:
            y_resampled = pd.Series(y_arr, name=y_name)
        else:
            y_resampled = y_arr
        
        return X_resampled, y_resampled
    
class ADAYSN:
    def __init__(self, n_neighbor=5, random_state=None, sampling_rate=1.0, sampling_strategy='auto', leaf_node=30):
        self.n_neighbor = n_neighbor
        self.random_gen = np.random.RandomState(random_state)
        self.sampling_rate = sampling_rate
        self.sampling_strategy = sampling_strategy
        self.leaf_node = leaf_node
    
    def fit_resampled(self, X, y):
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
            X_names = X.columns
        else:
            X_arr = np.array(X)
            X_names = None

        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0]
        
        if isinstance(y, pd.Series):
            y_arr = y.values
            y_name = y.name
        else:
            y_arr = np.array(y)
            y_name = None
            
        classes, counts = np.unique(y, return_counts=True)
        
        majority_cls = classes[counts.argmax()]
        n_majority = counts.max()
        
        valid_strategy = ['minority', 'not majority', 'auto']
        
        if self.sampling_strategy == 'minority':
            minority_cls = classes[counts.argmin()]
            resampled_label = [minority_cls]
        elif self.sampling_strategy == 'not majority' or 'auto':
            resampled_label = [cls for cls in classes if cls != majority_cls]
        else:
            raise ValueError(f'Parameter Sampling Strategy harus diisi dengan {valid_strategy}, mendapatkan {self.sampling_strategy}')
    
        nn_all = NearestNeighbor(n_neighbor=self.n_neighbor + 1, leaf_node=self.leaf_node)
        nn_all.fit(X_arr)
        
        X_synthetic = []
        y_synthetic = []
        
        for label_name in resampled_label:
            minority_idx = np.where(y_arr == label_name)[0]
            X_minority = X_arr[minority_idx]
            
            n_minority = len(minority_idx)
            n_generate = int((n_majority - n_minority) / self.n_neighbor)
            
            
            # Jumlah Label yang bukan dicari oleh label yang sedang di loop
            r = np.ones(n_minority)
            for i, x_i in enumerate(X_minority):
                idx_neighbor = nn_all.kneighbors([x_i], return_distance=False).squeeze()
                r[i] = np.sum(y_arr[idx_neighbor] != label_name) / self.n_neighbor
            
            # Normalisasi
            r_sum = np.sum(r)
            if r_sum == 0:
                r = np.ones(n_minority) / n_minority
            else:
                r /= r_sum
            
            n_synthetic_per_instance = np.round(r * n_generate).astype(int)
            
            nn_minority = NearestNeighbor(n_neighbor=min(self.n_neighbor + 1, n_minority), leaf_node=self.leaf_node)
            nn_minority.fit(X_minority)
            
            synthetic_sample = []
            
            for i, x_i in enumerate(X_minority):
                if n_synthetic_per_instance[i] <= 0:
                    continue
                
                k_to_use = min(self.n_neighbor, n_minority - 1)
                
                if k_to_use == 0:
                    continue
                
                neighbors_idx = nn_minority.kneighbors([X_minority], return_distance=False)
                
                for _ in range(n_synthetic_per_instance[i]):
                    neighbor = self.random_gen.randint(len(neighbors_idx))
                    x_neighbor = X_minority[neighbors_idx[neighbor]]
                    
                    lambda_ = self.random_gen.rand()
                    synthetic = x_i + lambda_ * (x_neighbor - x_i)
                    synthetic_sample.append(synthetic)
                
            X_synthetic.extend(synthetic_sample)
            y_synthetic.extend([label_name] * n_minority)
            

        if X_names is not None:
            X_synthetic = pd.DataFrame(X_synthetic, columns=X_names)
            X_resampled = pd.concat((X, X_synthetic)).reset_index(drop=True)
        else:
            X_synthetic = np.array(X_synthetic)
            X_resampled = np.concatenate((X, X_synthetic))
            
        if y_name is not None:
            y_synthetic = pd.Series(y_synthetic, name=y_name)
            y_resampled = pd.concat((y, y_synthetic)).reset_index(drop=True)
        else:
            y_synthetic = np.array(y_synthetic)
            y_resampled = np.concatenate((y, y_synthetic))
    
        return X_resampled, y_resampled
            
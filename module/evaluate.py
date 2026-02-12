import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from .metrics import one_hot_encode

def accuracy_error(y_pred, y_true):
    """
    Fungsi ini digunakan untuk menghitung akurasi prediksi yang dihasilkan oleh model.
    
    Parameters
    ---------
        y_pred (Series): Data yang diprediksi model.
        y_true (Series): Data asli untuk memeriksa kebenaran prediksi.
    
    Return
    ---------
        Nilai keakuratan dan nilai margin error berupa float.
    
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    # accuracy = len(np.where(y_pred == y_true)[0]) / len(y_true)
    accuracy = sum(1 for y_hat, y_i in zip(y_pred, y_true) if y_hat == y_i) / len(y_true)
    error = accuracy - 1
    return accuracy, error

def confusion_matrix(y_pred, y_true, cmap='Spectral', label_name=None, fig_size=(10, 5)):
    """
    Fungsi ini digunakan untuk melihat kebenaran hasil prediksi dengan membandingkan data benar yang terprediksi benar, atau data benar yang terprediksi salah.
    (cth. 1. Label A terprediksi A, 2. Label A terprediksi B, dan seterusnya)
    
    Parameters
    ---------
        y_pred (Series): Data yang diprediksi model.
        y_true (Series): Data asli untuk memeriksa kebenaran prediksi.
        cmap (str): Jenis warna map yang ingin digunakan.
        label_name (bool, default=None): Memunculkan nama label.
        fig_size (int, x dan y): Mengatur ukuran dari plot.
    
    Return
    ---------
        Mengembalikan visualisasi data yang menunjukan ketepatan dan kesalahan prediksi dalam bentuk plot heatmap.
    """
    
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)
    labels = np.unique(y_true)
    n_label = len(labels)
    
    matrix = np.zeros((n_label, n_label), dtype=int)
    
    for y_hat, y_i in zip(y_pred, y_true):
        matrix[y_hat, y_i] += 1
    
    plt.figure(figsize=fig_size)
    sns.heatmap(matrix, annot=True, fmt='d', cmap=cmap,
                xticklabels=[f"Actual {label_name[label] if label_name is not None else label}" for label in labels],
                yticklabels=[f"Predicted {label_name[label] if label_name is not None else label}" for label in labels])
    plt.show()

def precision_recall_f1score_support(y_pred, y_true, average='binary', label_pos=1):
    """
    Fungsi ini digunakan untuk mengevaluasi hasil prediksi model dengan memberikan nilai akurasi Precision, Recall, dan F1 Score.
    
    Parameters
    ---------
        y_pred (Series): Data yang diprediksi model.
        y_true (Series): Data asli untuk memeriksa kebenaran prediksi.
        average (string)
        label_pos (integer) : mengembalikan precision, recall, f1_score, dan support berdasarkan posisi label berlaku jika average 'binary'
    Return
    ---------
        Mengembalikan nilai precision, recall, f1_score dan support.
    """

    n_label = len(np.unique(y_true))

    y_pred_encoded = one_hot_encode(y_pred)
    y_true_encoded = one_hot_encode(y_true)
    
    fscore, precision_score, recall_score = [], [], []

    totaltp, totalfn, totalfp = 0, 0, 0

    weights = np.sum(y_true_encoded, axis=0)

    total_weight = np.sum(weights)


    for i in range(n_label):
        tp = np.sum((y_pred_encoded[:, i] == 1) & (y_true_encoded[:, i] == 1))
        fp = np.sum((y_pred_encoded[:, i] == 0) & (y_true_encoded[:  i] == 1))
        fn = np.sum((y_pred_encoded[:, i] != 1) & (y_true_encoded[:, i] == 0))
        support = np.sum(y_true_encoded[:, i])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        if (i + 1) == label_pos and average == 'binary':
            return precision, recall, f1_score, support

        fscore.append(f1_score)
        recall_score.append(recall)
        precision_score.append(precision)

        totaltp += tp
        totalfn += fn
        totalfp += fp
    
    if average == "weighted":
        precision_score = np.sum(np.array(precision_score) * weights) / total_weight
        recall_score = np.sum(np.array(recall_score) * weights) / total_weight
        fscore = np.sum(np.array(fscore) * weights) / total_weight
                
    elif average == "macro":
        
        precision_score = np.mean(precision_score)
        recall_score = np.mean(recall_score)
        fscore = np.mean(fscore)
    

    elif average == "micro":

        precision_score == totaltp / (totaltp + totalfp)
        recall_score == totaltp / (totaltp + totalfn)
        fscore == totaltp / (totaltp + totalfn)
    
    return precision_score, recall_score, fscore, total_weight

        

    


def classification_report(y_true, y_pred):
    """
    Fungsi ini digunakan untuk mengevaluasi hasil model prediksi dalam bentuk "laporan" dengan beberapa jenis akurasi.
    
    Parameters
    ---------
        y_true: array atau Series
                Data yang akan digunakan untuk menilai benar atau tidaknya hasil prediksi
        y_pred: array atau Series
                Data yang didapat dari hasil prediksi model.
                
    Return
    ---------
        DataFrame yang berisikan macam-macam nilai akurasi.
    """

    classes = np.unique(y_true)    
    label_indeces = np.arange(1, len(classes))
    report_data = {}
    
    total_correct = np.sum(y_true == y_pred)
    total_samples = len(y_true)
    
    for label in labels:
        tp = np.sum((y_pred == label) & (y_pred == label))
        fp = np.sum((y_pred == label) & (y_pred != label))
        fn = np.sum((y_pred != label) & (y_pred == label))
        support = np.sum(y_true == label)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        report_data.append({
            "class": label,
            "f1_score": f1_score,
            "support": support
        })
        
        df_report = pd.DataFrame(report_data).set_index("class")
        
        # Accuracy
        accuracy = total_correct / total_samples
        accuracy_row = pd.Series({"f1_score": accuracy, "support": support}, name="accuracy")
        
        # Weighted Average
        weights = df_report["support"] / total_samples 
        weighted_avg = np.sum(df_report["f1_score"] * weights)
        weighted_row = pd.Series({"f1_score": weighted_avg, "support": support}, name="weighted avg")
        
        # Macro Average
        macro_avg = np.mean(df_report["f1_score"])
        macro_row = pd.Series({"f1_score": macro_avg, "support": support}, name="macro avg")
        
        df_report = pd.concat([df_report, accuracy_row.to_frame().T, weighted_row.to_frame().T, macro_row.to_frame().T])
        
        return df_report.round(2)
    
# def precision_recall_f1score_support(y_pred, y_true, average='binary'):
    
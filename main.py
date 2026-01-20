
import pandas as pd
import numpy as np
import math
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_selection import mutual_info_classif, chi2
from skrebate import ReliefF
import warnings

warnings.filterwarnings("ignore")

# --- HBA Optimizasyon Sinifi ---
class HoneyBadgerAlgorithm:
    def __init__(self, obj_func, dim, pop_size=30, max_iter=50, lb=0, ub=1):
        self.obj_func = obj_func
        self.dim = dim
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.lb = lb
        self.ub = ub
        self.X = np.random.uniform(lb, ub, (pop_size, dim))
        self.fitness = np.zeros(pop_size)
        
    def optimize(self):
        # Baslangic
        for i in range(self.pop_size):
            self.fitness[i] = self.obj_func(self.X[i])
            
        best_idx = np.argmin(self.fitness) # Minimizasyon (hata orani)
        self.prey = self.X[best_idx].copy()
        self.best_score = self.fitness[best_idx]
        
        # Ana Dongu
        C = 2 # Sabit
        beta = 6 # Sabit
        
        for t in range(self.max_iter):
            alpha = C * math.exp(-t / self.max_iter) # Azalan faktor
            
            for i in range(self.pop_size):
                # Yogunluk (I)
                r2 = random.random()
                I = r2 * self.prey - self.X[i]
                
                F = 0
                r3 = random.random()
                r4 = random.random()
                r5 = random.random()
                
                if r5 < 0.5: # Kazma asamasi
                    F = 1
                else: # Bal asamasi
                    F = -1
                    
                X_new = self.X[i].copy()

                # Koku yogunlugu
                r_di = random.random()
                S = np.linalg.norm(self.X[i] - self.prey)**2
                di = r_di * S 
                
                r = random.random()
                if r < 0.5: # Kazma
                     term1 = self.prey
                     term2 = F * beta * I * self.prey
                     term3 = F * r3 * alpha * di * np.abs(np.cos(2 * np.pi * r4) * (1 - np.cos(2 * np.pi * r5)))
                     X_new = term1 + term2 + term3
                else: # Bal
                     r7 = random.random()
                     X_new = self.prey + F * r7 * alpha * di
                     
                # Sinir Kontrolu
                X_new = np.clip(X_new, self.lb, self.ub)
                
                # Degerlendirme
                new_fit = self.obj_func(X_new)
                
                if new_fit < self.fitness[i]:
                    self.fitness[i] = new_fit
                    self.X[i] = X_new
                    if new_fit < self.best_score:
                        self.best_score = new_fit
                        self.prey = X_new.copy()
                        
        return self.prey, self.best_score

# --- Yardimci Fonksiyonlar ---

def get_top_k_indices(scores, k):
    # Skorlar (agirliklar) ne kadar yuksekse ozellik o kadar onemlidir
    indices = np.argsort(scores)[::-1] # Azalan siralama
    return indices[:k]

def evaluate_subset(X_train, y_train, X_test, y_test, indices, classifiers):
    results = {}
    
    X_tr_sub = X_train[:, indices]
    X_te_sub = X_test[:, indices]
    
    for name, clf in classifiers.items():
        clf.fit(X_tr_sub, y_train)
        preds = clf.predict(X_te_sub)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average='weighted')
        results[name] = acc
        results[f"{name}_F1"] = f1
        
    return results

def main():
    print("Veri Yukleniyor...")
    try:
        df_train = pd.read_excel('train.xlsx')
        df_test = pd.read_excel('test.xlsx')
    except Exception as e:
        print(f"Dosya yukleme hatasi: {e}")
        return

    # Son sutun hedef (target), digerleri ozellik (feature)
    X_train = df_train.iloc[:, :-1].values
    y_train = df_train.iloc[:, -1].values
    X_test = df_test.iloc[:, :-1].values
    y_test = df_test.iloc[:, -1].values
    
    # On isleme
    # Eger etiketler string ise sayisala cevir
    if df_train.iloc[:, -1].dtype == 'object':
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)
        
    # Ozellikleri Olcekleme (0-1 arasi)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    n_features = X_train.shape[1]
    feature_names = df_train.columns[:-1]
    
    print(f"Ozellik Sayisi: {n_features}, Egitim Ornekleri: {len(X_train)}, Test Ornekleri: {len(X_test)}")
    
    # --- 1. Filtre Metotlari ---
    print("\n--- Baseline & Filtreler ---")
    
    # ReliefF
    print("ReliefF Hesaplaniyor...")
    fs_relief = ReliefF(n_features_to_select=n_features, n_neighbors=100)
    fs_relief.fit(X_train, y_train)
    relief_scores = fs_relief.feature_importances_
    
    # Information Gain (Bilgi Kazanci)
    print("Bilgi Kazanci (Gain) Hesaplaniyor...")
    ig_scores = mutual_info_classif(X_train, y_train)
    
    # Ki-Kare (Chi-Square)
    print("Ki-Kare (Chi-Square) Hesaplaniyor...")
    chi2_scores, p_values = chi2(X_train, y_train)
    
    # Kontrol icin ilk 5
    print("ReliefF Ilk 5 indeks:", np.argsort(relief_scores)[::-1][:5])
    print("IG Ilk 5 indeks:", np.argsort(ig_scores)[::-1][:5])
    print("Chi2 Ilk 5 indeks:", np.argsort(chi2_scores)[::-1][:5])

    # Siniflandiricilar
    classifiers = {
        'GNB': GaussianNB(),
        'RF': RandomForestClassifier(n_estimators=100, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5)
    }
    
    # Baseline (Tum ozellikler)
    print("\nBaseline Degerlendiriliyor (Tum Ozellikler)...")
    base_results = evaluate_subset(X_train, y_train, X_test, y_test, range(n_features), classifiers)
    for k, v in base_results.items():
        print(f"{k}: {v:.4f}")
        
    # --- 2. HBA Secimi ---
    print("\n--- Honey Badger Algorithm Secimi ---")
    
    # HBA Amac Fonksiyonu: Egitim seti uzerinde KNN-5 ile dogrulama hatasi
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    def fitness_wrapper(weights, k_target):
        # En iyi k ozelligi sec
        indices = get_top_k_indices(weights, k_target)
        
        # KNN Egit
        clf = KNeighborsClassifier(n_neighbors=5)
        clf.fit(X_tr[:, indices], y_tr)
        acc = clf.score(X_val[:, indices], y_val)
        return 1.0 - acc # Hatayi minimize et

    target_counts = [5, 10, 15, 20]
    
    final_results = []

    for K in target_counts:
        print(f"\nK={K} icin HBA Calistiriliyor...")
        
        func = lambda w: fitness_wrapper(w, K)
        
        optimizer = HoneyBadgerAlgorithm(func, dim=n_features, pop_size=30, max_iter=30)
        best_weights, best_err = optimizer.optimize()
        
        selected_indices = get_top_k_indices(best_weights, K)
        selected_names = feature_names[selected_indices]
        
        print(f"Secilen Ozellikler ({K}): {selected_names.tolist()}")
        
        # Filtre skorlari
        print(f"Ort. Relief Skoru: {np.mean(relief_scores[selected_indices]):.4f}")
        print(f"Ort. IG Skoru: {np.mean(ig_scores[selected_indices]):.4f}")
        print(f"Ort. Chi2 Skoru: {np.mean(chi2_scores[selected_indices]):.4f}")
        
        # Test Seti Degerlendirmesi
        res = evaluate_subset(X_train, y_train, X_test, y_test, selected_indices, classifiers)
        res['K'] = K
        res['ReliefF_Mean'] = np.mean(relief_scores[selected_indices])
        res['IG_Mean'] = np.mean(ig_scores[selected_indices])
        res['Chi2_Mean'] = np.mean(chi2_scores[selected_indices])
        final_results.append(res)
        
        for name, score in res.items():
            if name not in ['K', 'ReliefF_Mean', 'IG_Mean', 'Chi2_Mean']:
                print(f"  {name}: {score:.4f}")

    print("\n--- Sonuc Ozeti ---")
    df_results = pd.DataFrame(final_results)
    print(df_results)
    
    # --- Grafik Cizimi ---
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Baseline ekle
        baseline_row = {'K': 30, 'ReliefF_Mean': 0, 'IG_Mean': 0, 'Chi2_Mean': 0} 
        for k, v in base_results.items():
            baseline_row[k] = v
        
        df_plot = pd.concat([df_results, pd.DataFrame([baseline_row])], ignore_index=True)
        df_plot.sort_values('K', inplace=True)
        
        # 1. Cizgi Grafigi (Dogruluk Trendi)
        plt.figure(figsize=(10, 6))
        plt.plot(df_plot['K'], df_plot['GNB'], marker='o', label='GNB')
        plt.plot(df_plot['K'], df_plot['RF'], marker='s', label='RF')
        plt.plot(df_plot['K'], df_plot['KNN'], marker='^', label='KNN')
        
        plt.xlabel('Ozellik Sayisi (K)')
        plt.ylabel('Dogruluk (Accuracy)')
        plt.title('Siniflandirici Dogruluk Orani vs Ozellik Sayisi (HBA)')
        plt.legend()
        plt.grid(True)
        plt.xticks([5, 10, 15, 20, 30])
        plt.savefig('hba_accuracy_trend.png')
        print("Grafik kaydedildi: hba_accuracy_trend.png")
        
        # 2. Sutun Grafigi (Dogruluk Karsilastirma)
        plt.figure(figsize=(12, 6))
        df_melt = df_plot.melt(id_vars=['K'], value_vars=['GNB', 'RF', 'KNN'], var_name='Classifier', value_name='Accuracy')
        sns.barplot(data=df_melt, x='K', y='Accuracy', hue='Classifier')
        plt.title('Ozellik Sayisina Gore Dogruluk Karsilastirmasi')
        plt.ylim(0.85, 1.0)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.savefig('hba_accuracy_bar.png')
        print("Grafik kaydedildi: hba_accuracy_bar.png")

        # 3. Ozellik Kalitesi Grafigi (Filtre Skorlari)
        plt.figure(figsize=(10, 6))
        df_quality = df_results.copy()
        
        # Gorsellestirme icin normalize et
        cols = ['ReliefF_Mean', 'IG_Mean', 'Chi2_Mean']
        for c in cols:
             df_quality[c] = (df_quality[c] - df_quality[c].min()) / (df_quality[c].max() - df_quality[c].min() + 1e-9)

        plt.plot(df_quality['K'], df_quality['ReliefF_Mean'], marker='o', label='Ort. ReliefF', color='purple')
        plt.plot(df_quality['K'], df_quality['IG_Mean'], marker='s', label='Ort. IG', color='orange')
        plt.plot(df_quality['K'], df_quality['Chi2_Mean'], marker='^', label='Ort. Chi2 (Norm)', color='green')
        
        plt.xlabel('Ozellik Sayisi (K)')
        plt.ylabel('Normalize Edilmis Filtre Skoru')
        plt.title('Secilen Ozelliklerin Kalitesi (ReliefF, IG, Chi2)')
        plt.legend()
        plt.grid(True)
        plt.xticks([5, 10, 15, 20])
        plt.savefig('hba_feature_quality.png')
        print("Grafik kaydedildi: hba_feature_quality.png")

    except ImportError:
        print("Matplotlib/Seaborn bulunamadi, grafik cizilmiyor.")

if __name__ == "__main__":
    main()

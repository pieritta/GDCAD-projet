# preprocessing.py – Version améliorée avec sélection automatique du meilleur nombre de clusters pour GMM

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


def gmm_pca_preprocess(X_train, X_test, n_clusters=3, pca_variance=0.95, random_state=0):
    """
    Applique StandardScaler + PCA + GMM probabiliste avec sélection automatique de k via BIC.

    Args:
        X_train (pd.DataFrame): Données d'entraînement (capteurs)
        X_test (pd.DataFrame): Données de test (capteurs)
        n_clusters (int): Valeur par défaut si sélection BIC échoue
        pca_variance (float): Pourcentage de variance à conserver via PCA
        random_state (int): Contrôle la reproductibilité

    Returns:
        (X_train_prob, X_test_prob): DataFrames avec probabilités GMM
    """

    # Étape 1 : Filtrer uniquement les colonnes capteurs (si applicable)
    sensor_cols = [col for col in X_train.columns if col.startswith("sensor_")]
    if sensor_cols:
        X_train = X_train[sensor_cols].copy()
        X_test = X_test[sensor_cols].copy()

    # Étape 2 : Standardisation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Étape 3 : PCA
    pca = PCA(n_components=pca_variance, svd_solver='full')
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    # Étape 4 : Recherche du meilleur nombre de clusters via BIC
    lowest_bic = np.inf
    best_k = n_clusters
    best_gmm = None
    for k in range(1, 10):
        try:
            gmm_k = GaussianMixture(n_components=k, random_state=random_state)
            gmm_k.fit(X_train_pca)
            bic_score = gmm_k.bic(X_train_pca)
            if bic_score < lowest_bic:
                lowest_bic = bic_score
                best_k = k
                best_gmm = gmm_k
        except:
            continue

    # Si aucun GMM n'a fonctionné, utilise la valeur par défaut
    if best_gmm is None:
        best_gmm = GaussianMixture(n_components=n_clusters, random_state=random_state).fit(X_train_pca)

    # Étape 5 : Probabilités GMM comme nouvelles features
    X_train_prob = pd.DataFrame(best_gmm.predict_proba(X_train_pca), columns=[f'cluster_{i}' for i in range(best_k)])
    X_test_prob = pd.DataFrame(best_gmm.predict_proba(X_test_pca), columns=[f'cluster_{i}' for i in range(best_k)])

    return X_train_prob, X_test_prob

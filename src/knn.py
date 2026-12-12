import numpy as np


def knn_scores(distances, y_train, k):
    nb_val = distances.shape[0] #renvoie la taille de la première dimension de distances
    scores = np.empty((nb_val,y_train.shape[1]))
    for i in range(nb_val):
        k_voisins = (np.argsort(distances[i]))[:k]
        scores[i] = y_train[k_voisins].mean(axis=0) #.mean(axis=0) fait la moyenne le long des lignes, donc colonne par colonne 
    return scores

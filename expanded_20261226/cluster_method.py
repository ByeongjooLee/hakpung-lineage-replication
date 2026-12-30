def hd(X,seed):
 from umap import UMAP
 from hdbscan import HDBSCAN
 import warnings
 warnings.filterwarnings('ignore')
 U=UMAP(n_neighbors=15,n_components=5,min_dist=0,metric='cosine',random_state=seed,n_jobs=1).fit_transform(X)
 return HDBSCAN(min_cluster_size=8,min_samples=4,metric='euclidean',cluster_selection_method='eom').fit_predict(U)

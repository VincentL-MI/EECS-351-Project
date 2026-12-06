import pandas as pd 
from sklearn.tree import DecisionTreeClassifier, plot_tree 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix 
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

class Model:
    scale = True
    model_name = "unamed"
    best_params = None

    def __init__(self, X_train, Y_train, X_test, Y_test, out_dir, groups_train = None):
        self.out_dir = Path(out_dir)
        self.X_train = X_train
        self.Y_train = Y_train
        self.X_test = X_test
        self.Y_test = Y_test
        self.groups_train = groups_train

    def disp_conf(self):
        disp = ConfusionMatrixDisplay.from_predictions(self.Y_test, self.y_pred, xticks_rotation=45)

        fname_base = self.out_dir / self.model_name.replace(':', '').replace(' ', '_')
        fname_img = fname_base.with_suffix(".png")
        fname_report = fname_base.with_suffix(".txt")

        with open(fname_report, "w") as f:
            if self.best_params is not None:
                print(f"Best Params: {self.best_params}\n", file=f)
            print(classification_report(self.Y_test, self.y_pred, zero_division=0), file=f)

        disp.ax_.set_title(self.model_name)
        disp.figure_.tight_layout()
        disp.figure_.savefig(fname_img, dpi=150)

    def clean_features(self):
        #any infinite values become 0
        self.X_train = self.X_train.replace([np.inf, -np.inf], np.nan)
        self.X_test  = self.X_test.replace([np.inf, -np.inf], np.nan)

        #If columns are execisvely blank remove them
        blank_frac = self.X_train.isna().mean()
        keep = blank_frac[blank_frac <= 0.05].index
        self.X_train, self.X_test = self.X_train[keep], self.X_test[keep]

        medians = self.X_train.median()                   
        self.X_train = self.X_train.fillna(medians)
        self.X_test  = self.X_test.fillna(medians)

        #if any columns are constant, i.e. remove any information which does no provide value
        selector = VarianceThreshold().fit(self.X_train)
        keep = self.X_train.columns[selector.get_support()]  
        self.X_train, self.X_test = self.X_train[keep], self.X_test[keep]

        #if any columns contain basically the same info remove those
        corr = self.X_train.corr().abs()                                          
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))    
        to_drop = [col for col in upper.columns if (upper[col] > 0.95).any()]
        self.X_train, self.X_test = self.X_train.drop(columns=to_drop), self.X_test.drop(columns=to_drop)  

        if(self.scale):
            scaler = StandardScaler().fit(self.X_train)                  
            self.X_train = pd.DataFrame(scaler.transform(self.X_train), columns=self.X_train.columns, index=self.X_train.index)
            self.X_test  = pd.DataFrame(scaler.transform(self.X_test),  columns=self.X_test.columns,  index=self.X_test.index)
            pass

    def pca(self):
        self.X_train = self.X_train.replace([np.inf, -np.inf], np.nan)
        self.X_test  = self.X_test.replace([np.inf, -np.inf], np.nan)

        non_empty_cols = self.X_train.columns[self.X_train.notna().any()]
        self.X_train = self.X_train[non_empty_cols]
        self.X_test = self.X_test[non_empty_cols]

        clean_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()) 
            #("pca", PCA(n_components=20))
        ])

        self.X_train = clean_pipeline.fit_transform(self.X_train)
        self.X_test = clean_pipeline.transform(self.X_test)

        # ===== BEGIN CLAUDE-EDITED BLOCK (temporary: dump kept features to results) =====
        # X_train was turned into a numpy array above, so the pipeline only knows the
        # columns as x0, x1, ...; pass the real column names back in to recover them.
        kept_features = list(clean_pipeline[:-1].get_feature_names_out(input_features=np.asarray(non_empty_cols)))
        fname_features = self.out_dir / (self.model_name.replace(':', '').replace(' ', '_') + "_kept_features.txt")
        # Three naming schemes reach this point:
        #   tsfel:            wristMotion_accelerationX_<feature>[_<index>]  e.g. ..._LPCC_3
        #   dominant freq:    wristMotion_accelerationX_freq<i>[_magnitude]   (compute_prominant_freq)
        #   axis correlation: <sensor><xy|xz|yz>_corr, no prefix              (compute_correlations)
        # Each becomes (computation, signal, label); the per-axis signals and the
        # whole-sensor signals (correlations) are tracked as separate pools.
        import re
        by_feature = {}  # computation -> {signal: [labels]}
        sensor_level = set()  # computations whose "signal" is a whole sensor, not one axis
        for name in kept_features:
            m = re.fullmatch(r"([A-Za-z]+?)(xy|xz|yz)_corr", name)
            if m:
                base, signal, label = "Axis correlation", f"wristMotion_{m[1]}", m[2]
                sensor_level.add(base)
            else:
                parts = name.split("_", 2)
                signal, feat = ("_".join(parts[:2]), parts[2]) if len(parts) == 3 else ("?", name)
                label = feat
                fm = re.fullmatch(r"freq(\d+)(_magnitude)?", feat)
                if fm:
                    base = "Dominant frequency" + (" magnitude" if fm[2] else " (Hz)")
                    label = f"#{fm[1]}"
                else:
                    base, _, idx = feat.rpartition("_")
                    if not (base and idx.isdigit()):
                        base = feat
            by_feature.setdefault(base, {}).setdefault(signal, []).append(label)
        pools = {
            False: sorted({s for b, sigs in by_feature.items() if b not in sensor_level for s in sigs}),
            True: sorted({s for b, sigs in by_feature.items() if b in sensor_level for s in sigs}),
        }

        def where(base):
            sigs, pool = set(by_feature[base]), pools[base in sensor_level]
            missing = [s for s in pool if s not in sigs]
            if not missing:
                return f"all {len(pool)}"
            if len(missing) <= 3:
                return f"all {len(pool)} except {', '.join(missing)}"
            return ", ".join(sorted(sigs))

        with open(fname_features, "w") as f:
            #print(f"Kept {len(kept_features)} features (before PCA -> {clean_pipeline[-1].n_components_} components)", file=f)
            print(f"Kept {len(kept_features)} features: {len(by_feature)} distinct computations", file=f)
            print(f"  {len(pools[False])} per-axis signals: {', '.join(pools[False])}", file=f)
            if pools[True]:
                print(f"  {len(pools[True])} sensors (cross-axis features): {', '.join(pools[True])}", file=f)
            print("\nSUMMARY: what is computed, how many values per signal, and on which signals", file=f)
            print(f"{'computation':<40} {'per signal':>10}  signals", file=f)
            for base in sorted(by_feature, key=str.lower):
                counts = sorted({len(v) for v in by_feature[base].values()})
                per_sig = str(counts[0]) if len(counts) == 1 else f"{counts[0]}-{counts[-1]}"
                print(f"{base:<40} {per_sig:>10}  {where(base)}", file=f)

            print("\nFULL LIST (grouped by computation)", file=f)
            for base in sorted(by_feature, key=str.lower):
                print(f"\n[{base}]", file=f)
                for signal in sorted(by_feature[base]):
                    print(f"  {signal:<32} {', '.join(by_feature[base][signal])}", file=f)
        print(f"Kept {len(kept_features)} features, written to {fname_features}")
        # ===== END CLAUDE-EDITED BLOCK =====

class Tree(Model):
    scale = False
    model_name = "Decision Tree"
    def run(self, depth):
            self.model_name = f"Decision Tree: {depth}"
            self.pca()
            
            tree = DecisionTreeClassifier(max_depth=depth, class_weight="balanced",
                                          random_state=0)
            tree.fit(self.X_train, self.Y_train)
            self.y_pred = tree.predict(self.X_test)

            self.disp_conf()

class KNN(Model):
    model_name = "KNN"
    def run(self):
            self.pca()
            
            # n_neighbors: how many neighbors to look at
            # weights: uniform means all neighbors are weighed equally, distance means closer neighbors get higher weights
            # metrics: different metrics to compute distance
            # try uniform and distance weights against each neighbor parameter
            params = {
                "n_neighbors": [3, 5, 7, 9, 11],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"]
            }
            
            # Test all combinations by doing N-fold splits of training data
            # Trains on N-1 folds and tests on Nth fold and averages accuracy - retains highest accuracy
            # StratifiedGroupKFold keeps overlapping windows from the same file together and every fold has data on all exercises 
            cv = StratifiedGroupKFold(n_splits=5)
            knn = GridSearchCV(KNeighborsClassifier(), params, cv=cv, scoring="f1_macro", n_jobs=-1)
    
            # knn = KNeighborsClassifier()
            knn.fit(self.X_train, self.Y_train, groups=self.groups_train)
            self.best_params = knn.best_params_
            self.y_pred = knn.predict(self.X_test)

            self.disp_conf()

class Bayes(Model):
    model_name = "Naive Bayes"
    def run(self):
            self.pca()

            classes = sorted(set(self.Y_train))
            bayes = GaussianNB(priors=[1 / len(classes)] * len(classes))
            
            bayes.fit(self.X_train, self.Y_train)
            self.y_pred = bayes.predict(self.X_test)

            self.disp_conf()


class SVM(Model):
    model_name = "SVM"
    def run(self):
            self.pca()

            svm = SVC(class_weight="balanced")
            svm.fit(self.X_train, self.Y_train)
            self.y_pred = svm.predict(self.X_test)

            self.disp_conf()

class NN(Model):
    model_name = "Neural Network"
    def run(self):
            self.pca()

            nn = MLPClassifier()
            nn.fit(self.X_train, self.Y_train)
            self.y_pred = nn.predict(self.X_test)

class Forest(Model):
    model_name = "Forest"
    def run(self):
            self.pca()

            forest = RandomForestClassifier(class_weight="balanced")
            forest.fit(self.X_train, self.Y_train)
            self.y_pred = forest.predict(self.X_test)

            self.disp_conf()
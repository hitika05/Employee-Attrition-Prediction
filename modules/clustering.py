import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


class ClusteringAnalysis:
    def __init__(self):
        self.data = None

    def load_data(self, data):
        self.data = data.copy()
        return self.data

    def _to_attrition_binary(self, s):
        s2 = s.fillna("").astype(str).str.strip().str.lower()
        return s2.apply(lambda v: 1 if v in ("yes", "y", "1", "true", "t") else 0)

    def _candidate_numeric(self):
        nums = self.data.select_dtypes(include=[np.number]).columns.tolist()
        if not nums:
            return []
        # Exclude discrete rate columns, Age, and ordinal/categorical features
        # Age creates horizontal banding due to integer values
        exclude = ['HourlyRate', 'DailyRate', 'MonthlyRate', 'Age', 'JobLevel', 
                   'StockOptionLevel', 'JobInvolvement', 'PerformanceRating',
                   'EnvironmentSatisfaction', 'JobSatisfaction', 'WorkLifeBalance',
                   'RelationshipSatisfaction', 'Education', 'EmployeeCount', 
                   'StandardHours', 'Over18']
        nums = [c for c in nums if c not in exclude]
        if not nums:
            return []
        # Prefer truly continuous features with >30 unique values for smoother clusters
        cont = [c for c in nums if self.data[c].nunique(dropna=True) > 30]
        if cont:
            return cont
        return list(self.data[nums].var().sort_values(ascending=False).index)

    def _choose_pair(self):
        cand = self._candidate_numeric()
        if len(cand) == 0:
            return None, None
        if "Attrition" in self.data.columns:
            try:
                y = self._to_attrition_binary(self.data["Attrition"])
                scores = {c: abs(self.data[c].corr(y)) if pd.api.types.is_numeric_dtype(self.data[c]) else 0.0 for c in cand}
                ranked = sorted(cand, key=lambda c: scores.get(c, 0.0), reverse=True)
            except Exception:
                ranked = cand
        else:
            ranked = cand
        x = ranked[0]
        y = ranked[1] if len(ranked) > 1 else ranked[0]
        return x, y

    def perform_clustering_analysis(self):
        if self.data is None:
            st.error("Please load data first")
            return
        st.markdown("### K-Means Clustering")
        x_col, y_col = self._choose_pair()
        if x_col is None or y_col is None:
            st.warning("No suitable numeric features found")
            return
        df_plot = self.data[[x_col, y_col]].dropna().copy()
        if df_plot.empty:
            st.info("No rows after dropping NA")
            return
        X = df_plot.values.astype(float)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        # Use k=3 for cleaner visualization like ideal clustering
        best_k = 3
        best_sil = -1.0
        if len(Xs) >= 30:
            # Still test k=2-5 but prefer k=3 if silhouette is close
            for k in range(2, min(6, len(Xs))):
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                labs = km.fit_predict(Xs)
                try:
                    s = silhouette_score(Xs, labs)
                except Exception:
                    s = -1
                # Prefer k=3 with slight bias (accept if within 0.05 of best)
                if k == 3 and s >= best_sil - 0.05:
                    best_sil = s
                    best_k = k
                elif s > best_sil + 0.05:
                    best_sil = s
                    best_k = k
        km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)
        df_plot = df_plot.reset_index().rename(columns={"index": "orig_index"})
        df_plot["Cluster"] = labels.astype(str)
        cents = scaler.inverse_transform(km.cluster_centers_)
        def _jitter(col):
            # Apply stronger jitter to Age-like features, lighter to truly continuous
            nuniq = df_plot[col].nunique(dropna=True)
            if nuniq <= 50:  # Semi-discrete features like Age
                scale = df_plot[col].astype(float).std(ddof=0) or 1.0
                return df_plot[col] + np.random.normal(scale=scale * 0.05, size=len(df_plot))
            return df_plot[col]
        plot_df = df_plot.copy()
        plot_df[x_col] = _jitter(x_col)
        plot_df[y_col] = _jitter(y_col)
        # Use brighter, more distinct colors for better visualization
        fig = px.scatter(plot_df, x=x_col, y=y_col, color="Cluster", 
                        title=f"K-Means Clustering (k={best_k}): {x_col} vs {y_col}", 
                        color_discrete_sequence=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'],
                        opacity=0.7)
        for i, c in enumerate(cents):
            fig.add_trace(go.Scatter(x=[c[0]], y=[c[1]], mode="markers+text", 
                                    marker=dict(symbol="x", size=15, color="black", line=dict(width=2)), 
                                    text=[f"C{i}"], textposition="top center", 
                                    showlegend=False, name=f"Centroid {i}"))
        fig.update_layout(height=600, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("#### Cluster Distribution")
        for cid, cnt in df_plot["Cluster"].value_counts().sort_index().items():
            st.markdown(f"- Cluster {cid}: {cnt} rows ({cnt/len(df_plot):.1%})")

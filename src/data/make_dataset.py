# Import Libraries
from datetime import datetime
import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy.stats import mode as scipy_mode
from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import KMeans
import joblib


class PreprocessPipeline():
    def __init__(
        self,
        demo: pd.DataFrame,
        prev: pd.DataFrame,
        perf: pd.DataFrame,
        train: bool,
        artefacts_path: str = '../../artefacts',
        save_path: str = '../../data/processed'
    ):
        self.demo = demo
        self.prev = prev
        self.perf = perf
        self.train = train
        self.artefacts_path = artefacts_path
        self.save_path = save_path
        self.merged_data = pd.DataFrame()
        self.encoded_data = pd.DataFrame()

    def run(self, non_train_prefix: str = "test", online_mode: bool = False):
        self.preprocess_demo()
        self.preprocess_prev()
        self.preprocess_perf()
        self.merge_data()
        self.encode_data()

        if online_mode:
            return self.encoded_data
        if self.train:
            self.encoded_data.to_csv(
                self.save_path+"/train_processed.csv",
                index=False
            )
        else:
            self.encoded_data.to_csv(
                self.save_path+f"/{non_train_prefix}_processed.csv",
                index=False
            )

    def preprocess_demo(self):
        # calculate customer ages in days
        self.demo["age"] = self.demo["birthdate"].apply(
            lambda x: (
                datetime(2026, 5, 28, 20) - datetime.fromisoformat(x)
            ).days
        )
        self.demo.drop(['birthdate'], axis=1, inplace=True)

        # drop cols with high degrees of missing values
        self.demo.drop(
            ["bank_branch_clients", "level_of_education_clients"],
            axis=1,
            inplace=True
        )

        # fill missing values
        self.demo["employment_status_clients"] = self.demo.groupby(
            "bank_name_clients"
        )["employment_status_clients"].transform(self.random_categorical_fill)

        # drop duplicate values
        self.demo.drop_duplicates(subset=["customerid"], inplace=True)

        # get location clusters
        self.demo = self.get_location_clusters(self.demo)

    def preprocess_prev(self):
        # drop referral column
        self.prev.drop(['referredby'], axis=1, inplace=True)

        # get previous loans statistics
        stats_data = []
        for cid in self.prev['customerid'].unique():
            stats_data.append(self.get_customer_loan_stats(self.prev, cid))

        self.prev = pd.DataFrame(stats_data)

    def preprocess_perf(self):
        # drop unnecessary columns
        self.perf.drop(
            ['referredby', 'approveddate',
             'creationdate', 'systemloanid', 'loannumber'],
            axis=1,
            inplace=True
        )

    def merge_data(self):
        demo_n_stats = pd.merge(
            self.demo, self.prev, on='customerid', how='outer'
        )
        combined_data = pd.merge(
            demo_n_stats, self.perf, on='customerid', how='right'
        )

        self.merged_data: pd.DataFrame = self.fill_na_smart(combined_data)

    def encode_data(self):
        if self.train:
            # Strip targets and customer ids
            targets = self.merged_data['good_bad_flag']
            targets = targets.map({'Good': 1, 'Bad': 0})
            self.merged_data.drop(['good_bad_flag'], axis=1, inplace=True)
            categorical_cols = self.merged_data.select_dtypes(
                include=['str']
            ).columns.tolist()
            categorical_cols.remove('customerid')

            # encode and save artefacts
            encoder = OneHotEncoder(drop='if_binary', sparse_output=False)
            encoder = encoder.fit(self.merged_data[categorical_cols])
            joblib.dump(
                categorical_cols,
                self.artefacts_path+"/categorical_cols.pkl"
            )
            joblib.dump(encoder, self.artefacts_path+"/OHEncoder.pkl")

        categorical_cols: list = joblib.load(
            self.artefacts_path+"/categorical_cols.pkl"
        )
        encoder: OneHotEncoder = joblib.load(
            self.artefacts_path+"/OHEncoder.pkl"
        )
        encoded_array: np.ndarray = encoder.transform(
            self.merged_data[categorical_cols]
        )  # type: ignore
        encoded_columns = pd.DataFrame(
            encoded_array,
            columns=encoder.get_feature_names_out(categorical_cols)
        )
        self.merged_data.drop(categorical_cols, axis=1, inplace=True)
        self.encoded_data = pd.concat(
            [self.merged_data, encoded_columns],
            axis=1
        )
        if self.train:
            self.encoded_data = pd.concat(
                [self.encoded_data, targets],
                axis=1
            )

    @staticmethod
    def random_categorical_fill(group: pd.Series):
        # Drop missing values to create the "donor pool"
        valid_values = group.dropna()

        # If the entire group is missing, return unchanged
        if valid_values.empty:
            return group

        num_missing = group.isna().sum()

        # Randomly sample from existing categories with replacement
        random_samples = valid_values.sample(
            n=num_missing,
            replace=True,
            random_state=42
        ).values

        # Insert the random samples into the missing slots
        group[group.isna()] = random_samples
        return group

    def fill_na_smart(self, df: DataFrame) -> DataFrame:
        df = df.copy()

        if self.train:
            fill_values = {}
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    # Numerical column -> fill with median
                    fill_values[col] = df[col].median()
                else:
                    # Categorical column -> fill with mode
                    fill_values[col] = df[col].mode()[0]
            joblib.dump(
                fill_values,
                self.artefacts_path+"/fill_values"
            )
        else:
            fill_values: dict = joblib.load(
                self.artefacts_path+"/fill_values"
            )

        for col, val in fill_values.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)
        return df

    def get_location_clusters(self, df: pd.DataFrame):
        if self.train:
            kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
            kmeans.fit(df[['latitude_gps', 'longitude_gps']])
            joblib.dump(
                kmeans,
                self.artefacts_path+"/clusters.pkl"
            )
        kmeans: KMeans = joblib.load(self.artefacts_path+"/clusters.pkl")
        df['location_cluster'] = kmeans.predict(
            df[['latitude_gps', 'longitude_gps']]
        )
        return df

    def safe_mode(self, series: pd.Series):
        """Return a scalar mode, or np.nan if it can't be computed."""
        series = series.dropna()
        if series.empty:
            return np.nan
        try:
            result = scipy_mode(series, keepdims=True)
            return result.mode[0]
        except Exception:
            # fallback: pandas mode (handles ties by returning the first)
            m = series.mode()
            return m.iloc[0] if not m.empty else np.nan

    def get_customer_loan_stats(self, prev_df: pd.DataFrame, customer_id: str):
        date_cols = [
            'creationdate', 'closeddate', 'firstrepaiddate', 'firstduedate'
        ]
        numeric_cols = ['loanamount', 'totaldue', 'termdays']

        sample_cust_data = prev_df[prev_df['customerid'] == customer_id].copy()

        if sample_cust_data.empty:
            raise ValueError(
                f"No records found for customerid={customer_id!r}"
            )

        # --- Convert date columns safely ---
        for col in date_cols:
            if col in sample_cust_data.columns:
                sample_cust_data[col] = pd.to_datetime(
                    sample_cust_data[col], errors='coerce'
                )
            else:
                raise KeyError(
                    f"Expected date column '{col}' not found in data"
                )

        # --- Convert numeric columns safely ---
        for col in numeric_cols:
            if col in sample_cust_data.columns:
                sample_cust_data[col] = pd.to_numeric(
                    sample_cust_data[col], errors='coerce'
                )
            else:
                raise KeyError(
                    f"Expected numeric column '{col}' not found in data"
                )

        num_loans = len(sample_cust_data)

        sum_loans_taken = np.nansum(sample_cust_data['loanamount'])
        sum_fees_paid = np.nansum(
            sample_cust_data['totaldue']
        ) - sum_loans_taken

        # Diff in days btw creation and closed date
        # (drop rows where either date is missing)
        valid_close = sample_cust_data.dropna(
            subset=['creationdate', 'closeddate', 'termdays']
        )
        if not valid_close.empty:
            days_diff = (
                valid_close['creationdate'] - valid_close['closeddate']
            ).dt.days
            closed_within_term = (
                days_diff.abs() < valid_close['termdays']
            ).sum() / len(valid_close)
        else:
            closed_within_term = np.nan

        # Early first payments (drop rows with missing dates)
        valid_first = sample_cust_data.dropna(
            subset=['firstrepaiddate', 'firstduedate']
        )
        early_first_payments = (
            valid_first['firstrepaiddate'] < valid_first['firstduedate']
        ).sum() / len(valid_first)

        loan_amounts = sample_cust_data['loanamount'].dropna()
        fees_paid = (
            sample_cust_data['totaldue'] - sample_cust_data['loanamount']
        ).dropna()
        terms = sample_cust_data['termdays'].dropna()

        stats = {
            'customerid': customer_id,
            'num_loans': num_loans,
            'sum_loans_taken': sum_loans_taken,
            'sum_fees_paid': sum_fees_paid,
            'closed_within_term': closed_within_term,
            'early_first_payments': early_first_payments,
            'mean_loans_taken': np.mean(
                loan_amounts
            ) if not loan_amounts.empty else np.nan,
            'median_loans_taken': np.median(
                loan_amounts
            ) if not loan_amounts.empty else np.nan,
            'mode_loans_taken': self.safe_mode(loan_amounts),
            'mean_fees_paid': np.mean(
                fees_paid
            ) if not fees_paid.empty else np.nan,
            'median_fees_paid': np.median(
                fees_paid
            ) if not fees_paid.empty else np.nan,
            'mode_fees_paid': self.safe_mode(fees_paid),
            'mean_term': np.mean(terms) if not terms.empty else np.nan,
            'median_term': np.median(terms) if not terms.empty else np.nan,
            'mode_term': self.safe_mode(terms),
        }

        return stats

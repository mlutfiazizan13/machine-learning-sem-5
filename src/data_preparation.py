import os
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split


# Get the absolute path to the base project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Collection
df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "kelulusan_mahasiswa.csv"))
print(df.info())
print(df.head())


#Cleaning
print(df.isnull().sum())
df = df.drop_duplicates()

sns.boxplot(x=df['IPK'])


#Exploratory Data Analysis (EDA)
print(df.describe())
sns.histplot(df['IPK'], bins=10, kde=True)
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus')
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")

#Feature Engineering
df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']


df.to_csv(os.path.join(BASE_DIR, "dataset", "processed_kelulusan.csv"), index=False)


#Splitting Dataset
X = df.drop('Lulus', axis=1)
y = df['Lulus']

# print("Class counts in full dataset:")
# print(df['Lulus'].value_counts())

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=1)

print(y_temp)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)
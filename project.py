import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print(sns.get_dataset_names())
df = sns.load_dataset("IMDB.Dataset")
print(df.head(10))
print(df.shape)
print(df.tail())
print(df.isnull().sum())
print(df.describe())
print(df.dtypes)
print(df.info())


print(df.describe(include="all"))
print(df.corr(numeric_only=True))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.show()


df.select_dtypes(include=[np.number]).hist(figsize=(12,8))
plt.show()


df.select_dtypes(include=[np.number]).plot(kind="box", subplots=True, layout=(3,2),sharex=False, sharey=False, figsize=(8,12))
plt.show()

print(df.date.value_counts())
print(df.movie.value_counts())
print(df.genre.value_counts())

sns.countplot(data=df, x="date")
plt.show()

sns.countplot(data=df, x="movie")
plt.show()

sns.countplot(data=df, x="genre")
plt.show()

sns.countplot(data=df, x="date", hue="genre")
plt.show()

sns.countplot(data=df, x="movie", hue="genre")
plt.show()

sns.countplot(data=df, x="movie", hue="date")
plt.show()
sns.pairplot(data=df, hue="genre")
plt.show()
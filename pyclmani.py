import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine

#READ THE DATASET
df=pd.read_csv('tvm_road_accidents.csv')

#DATA EXPLORATION
print(df.head(3))#shows the first 3 rows of the dataset
print(df.info())#shows the summary of the dataset
print(df.shape)#shows the number of rows and columns in the dataset
print(df.describe())#shows the statistical summary of the dataset
print(df.duplicated().sum())#shows the number of duplicate rows in the dataset
print("Missing Values:",df.isnull().sum()) #shows the number of missing values in each column
print("Duplicate:",df.duplicated().sum())#shows the number of duplicate rows in the dataset



#Convert the Date column to datetime format
df["Date"] = pd.to_datetime(df["Date"])

#converts all column names to lowercase
df.columns = df.columns.str.lower()



#DATA ANALYSIS USING PANDAS
#1. Accidents per location
result1=df.groupby('location_name')['accident_id'].count()
print("Accidents per Location:\n",result1)
print()
#2.Vehicles involved in accidents
result2=df.groupby('vehicle_type')['accident_id'].count()
print("Vehicles involved in Accidents:\n",result2)
print()

#3.Cause of accidents
result3=df.groupby('cause')['accident_id'].count()
print("Cause of Accidents:\n",result3)
print()

#4.accidents per time of day
result4=df.groupby('time_of_day')['accident_id'].count()
print("Accidents per Time of Day:\n",result4)
print()

#5.Average response time and location
result5=df.groupby('location_name')['emergency_response_time_min'].mean()
print("Average Response Time per Location:\n",result5)
print()

#6. Total vehicles involved in accident according to this dataset
result6=df['vehicle_type'].value_counts()
print("Total Vehicles involved in Accidents:\n",result6)
print()

#7. Total deaths by vehicle type
result7=df.groupby('vehicle_type')['persons_killed'].sum()
print("Total Deaths by Vehicle Type:\n",result7)
print()

#8. Total injuries by vehicle type
result8=df.groupby('vehicle_type')['persons_injured'].sum()
print("Total Injuries by Vehicle Type:\n",result8)
print()  

#9. Total accidents v/s weather conditions
result9=df.groupby('weather_condition')['accident_id'].count()
print("Total Accidents v/s Weather Conditions:\n",result9)
print()


#DATA VISUALIZATION TO UNDERSTAND THE REALTION BETWEEN VARIABLES

#UNIVARIATE_ANALYSIS

#1. Accidents per location
plt.figure(figsize=(9,5))
ax=sns.countplot(df,x='location_name',color='grey',hatch='/')
for label in ax.containers:
    ax.bar_label(label,label_type='edge')
plt.title("Accidents per Location")
plt.xlabel("Location")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#2. Vehicles involved in accidents
plt.figure(figsize=(9,5))
ax=sns.countplot(df,x='vehicle_type',color='grey',hatch='/')
for label in ax.containers:
    ax.bar_label(label,label_type='edge')
plt.title("Vehicles involved in Accidents")
plt.xlabel("Vehicle Type")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#3. Cause of accidents
plt.figure(figsize=(9,5))
ax=sns.countplot(df,x='cause',color='grey',hatch='/')
for label in ax.containers:                 
    ax.bar_label(label,label_type='edge')               
plt.title("Cause of Accidents")
plt.xlabel("Accident Cause")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#4. Accidents per time of day
plt.figure(figsize=(9,5))
ax=sns.countplot(df,x='time_of_day',color='grey',hatch='/')
for label in ax.containers:
    ax.bar_label(label,label_type='edge')   
plt.title("Accidents per Time of Day")
plt.xlabel("Time of Day")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#BIVARIATE_ANALYSIS
#1.Average response time and location
ax=df.groupby('location_name')['emergency_response_time_min'].mean().plot(kind='bar',color='grey',hatch='/')
plt.bar_label(ax.containers[0],label_type='edge',fmt='%.2f')
plt.title("Average Response Timer per Location")
plt.xlabel("Location")
plt.ylabel("Average Response Time (min)")
plt.xticks(rotation=75)
plt.tight_layout()
plt.show()

#2.cause v/s severity
plt.figure(figsize=(9,5))
ax=sns.countplot(df,x='cause',hue='severity',order=df['cause'].value_counts().index)
for label in ax.containers:
    ax.bar_label(label,label_type='edge')
plt.title("Cause V/s severity")
plt.xlabel("Accident Cause")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#3. Total deaths by vechicle type
ax=df.groupby('vehicle_type')['persons_killed'].sum().sort_values(ascending=False).plot(kind='bar',color='grey',hatch='/')
for label in ax.containers:
    ax.bar_label(label,label_type='edge')
plt.title("Total Deaths by Vehicle Type")
plt.xlabel("Vehicle Type")
plt.ylabel("Number of Persons Killed")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#4. Total persons injured by vehicle type
ax=df.groupby('vehicle_type')['persons_injured'].sum().sort_values(ascending=False).plot(kind='bar',color='grey',hatch='/')
for label in ax.containers:
    ax.bar_label(label,label_type='edge')
plt.title("Total Persons Injured by Vehicle Type")
plt.xlabel("Vehicle Type")
plt.ylabel("Number of Persons Injured")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


#5. total accidents v/s weather conditiions
ax=sns.countplot(df,x='weather_condition',hue='vehicle_type',order=df['weather_condition'].value_counts().index)
for label in ax.containers:
    ax.bar_label(label,label_type='edge')
plt.title("Total Accidents v/s Weather Conditions")
plt.xlabel("Weather Conditions")
plt.ylabel("Number of Accidents")   
plt.xticks(rotation=45)
plt.tight_layout()  
plt.show()

#3.MULTIVARIATE_ANALYSIS

# Text to encoded numbers
df["severity_score"] = df["severity"].map({"Minor": 1, "Grievous": 2, "Fatal": 3})
df["weather_score"] = df["weather_condition"].map({"Clear": 1, "Cloudy": 2, "Rain": 3, "Heavy Rain": 4})
df["congestion_score"] = df["congestion_level"].map({"Low": 1, "Medium": 2, "High": 3, "Severe": 4})

# Vehicle type -> 0/1 columns
d = pd.get_dummies(df, columns=["vehicle_type"], dtype=int)
vehicle = d.filter(like="vehicle_type_")
other = d[["severity_score", "weather_score", "congestion_score", "avg_speed_kmph"]]

# Heatmap
sns.heatmap(other.apply(vehicle.corrwith), annot=True, fmt=".2f",center=0 ,cmap="coolwarm")
plt.tight_layout()
plt.show()


#PUSHING THE DATA TO MYSQL DATABASE

'''
username = 'root'
password='system'
host='localhost'
port=3306

database='tvm_road_accidents'
engine=create_engine(f'mysql+pymysql://{username}:{password}@{host}:{port}/{database}')
table_name='tvm_accidents'

df.to_sql(table_name,engine, if_exists='replace', index=False)

print(f"Data pushed to MySQL database '{database}' in table '{table_name}' successfully.")

'''


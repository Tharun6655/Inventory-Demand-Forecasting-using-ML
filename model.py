import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sb 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder,StandardScaler 
from sklearn import metrics
from sklearn.svm import SVC 
from xgboost import XGBRegressor 
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error as mae 


import warnings
warnings.filterwarnings('ignore')



df=pd.read_csv('./Data/train.csv')
print(df.head())
print(df.tail())

print(df.shape) 
print(df.info()) 

print(df.describe())

parts=df['date'].str.split('-',n=3,expand=True)
df['year']=parts[0].astype('int')
df['month']=parts[1].astype('int')
df['day']=parts[2].astype('int')

print(df.head())


from datetime import datetime 
import holidays 

def weekday_weekend(year,month,day):
    d = datetime(year, month, day)
    return 1 if d.weekday() > 4 else 0

df['weekend']=df.apply(lambda x: weekday_weekend(x['year'], x['month'], x['day']), axis=1)

print(df.head()) 

indian_holidays=holidays.country_holidays('IN')
df['holidays']=df['date'].apply(lambda x:1 if indian_holidays.get(x) else 0)
print(df.head()) 

df['m1']=np.sin(df['month']*(2*np.pi/12))
df['m2']=np.cos(df['month']*(2*np.pi/12))
print(df.head()) 


def which_day(year, month, day):
    return datetime(year, month, day).weekday()

df['weekday'] = df.apply(lambda x: which_day(x['year'], x['month'], x['day']), axis=1) 

print(df.head()) 

df.drop('date', axis=1, inplace=True) 
print(df.head())

df['store'].unique(),df['item'].unique()
print(df.head()) 

df['weekend']=df['weekday'].apply(lambda x:1 if x>5 else 0)
features=['store','year','month','weekday','weekend','holidays']

plt.subplots(figsize=(18, 10))

for i, col in enumerate(features):
    plt.subplot(2, 3, i + 1)
    df.groupby(col)['sales'].mean().plot.bar(color='green')
    plt.title(f'Average Sales by {col}', fontsize=14)
    plt.xlabel(col, fontsize=12)
    plt.xticks(rotation=45)

# # Increase spacing
plt.subplots_adjust(
    hspace=0.4, 
    wspace=0.3  
)

plt.show()

#variations of the stock in an month 
plt.figure(figsize=(10,5))
df.groupby('day').mean()['sales'].plot(color='red') #avg stock required in a day in one month
plt.title('Average variations of stock in an day')

plt.show()


# #moving average stock 30 days  to analyze the trend cycle 
plt.figure(figsize=(15,10))

window_size=30 
data=df[df['year']==2013]

print(data.head())

windows=data['sales'].rolling(window_size)
sma=windows.mean()
sma=sma[window_size-1:]

data['sales'].plot()
sma.plot()
plt.legend()
plt.show()


# #distribution of the sales data and identifying outliers  
plt.subplots(figsize=(12, 5))
plt.title('Distribution of sales data')
plt.subplot(1, 2, 1)
sb.distplot(df['sales'])

plt.subplot(1, 2, 2)
sb.boxplot(df['sales'])
plt.show() 


# #identifying co-rrelation between features   
plt.figure(figsize=(10, 10))
sb.heatmap(df.corr() > 0.8,
           annot=True,
           cbar=False)
plt.title('Identifying highly correlated data')
plt.show()


df=df[df['sales']<140]


features=df.drop(['sales','year'],axis=1)
target=df['sales'].values

X_train,X_val,y_train,y_val=train_test_split(features,target,test_size=0.05,random_state=22) 

print(X_train.shape,y_train.shape) 


scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_val=scaler.transform(X_val)

models=[LinearRegression(),XGBRegressor(),Lasso(),Ridge()]

output = {}

for model in models:
   
    model.fit(X_train, y_train)
    
 
    train_predict = model.predict(X_train)
    val_predict = model.predict(X_val)
    
    
    model_name = model.__class__.__name__
    print(f'{model_name} completed.')
    
   
    output[model_name] = {
        'Train MAE': mae(y_train, train_predict),
        'Validation MAE': mae(y_val, val_predict)
    }


print("\nFinal Results Dictionary:",output)


for i in range(4):
    models[i].fit(X_train,y_train)
    print(f'{models[i]}:')
    train_predict=models[i].predict(X_train)
    print(f'Training Error:',mae(y_train,train_predict))

    val_predict=models[i].predict(X_val)
    print(f'Validation Error',mae(y_val,val_predict))
    print()



import json 
print(json.dumps(output, indent=4))

model_names = list(output.keys())
train_errors = [output[m]['Train MAE'] for m in model_names]
validation_errors = [output[m]['Validation MAE'] for m in model_names]


sorted_indices = np.argsort(validation_errors)
model_names = [model_names[i] for i in sorted_indices]
train_errors = [train_errors[i] for i in sorted_indices]
validation_errors = [validation_errors[i] for i in sorted_indices]

            
x = np.arange(len(model_names))
width = 0.35

#model comparision based on the Validation error and MAE error
fig, ax = plt.subplots(figsize=(8, 5))
rects1 = ax.bar(x - width/2, train_errors, width, label='Train MAE', color='#1f77b4')
rects2 = ax.bar(x + width/2, validation_errors, width, label='Validation MAE', color='#ff7f0e')

 
ax.set_ylabel('Mean Absolute Error (MAE)')
ax.set_title('Model Performance Comparison (MAE)')
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=15)
ax.legend()

plt.tight_layout()
plt.show()












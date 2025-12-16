import matplotlib.pyplot as plt
import pandas as pd
import numpy as np 
from sklearn import linear_model
from sklearn.metrics import r2_score
df = pd.read_csv(r"D:\python\numpy\fuel consumption\FuelConsumptionCo2.csv")
print(df.head())
print(df.describe())
cdf=df[['ENGINESIZE','CYLINDERS','FUELCONSUMPTION_COMB','CO2EMISSIONS']]
print(cdf.head(5))
v=cdf[['ENGINESIZE','CYLINDERS','FUELCONSUMPTION_COMB','CO2EMISSIONS']]
v.hist()
plt.scatter(cdf.FUELCONSUMPTION_COMB,cdf.CO2EMISSIONS,color='blue')
plt.xlabel("FUELCONSUMPTION_COMB")
plt.ylabel("CO2EMISSIONS")
plt.show()
msk = np.random.rand(len(df)) < 0.8
train = cdf[msk]
test = cdf[~msk]
plt.scatter(train.ENGINESIZE, train.CO2EMISSIONS,  color='blue')
plt.xlabel("Engine size")
plt.ylabel("Emission")
plt.show()
regr=linear_model.LinearRegression()
train_x=np.asanyarray(train[["ENGINESIZE"]])
train_y=np.asanyarray(train[["CO2EMISSIONS"]])
regr.fit(train_x,train_y)
print("INTERCEPT:",regr.intercept_)
print("COEFFICIENT:",regr.coef_)
plt.scatter(train.ENGINESIZE, train.CO2EMISSIONS,  color='blue')
plt.plot(train_x, regr.coef_[0][0]*train_x + regr.intercept_[0], '-r')
plt.xlabel("Engine size")
plt.ylabel("Emission")
plt.show()
test_x = np.asanyarray(test[["ENGINESIZE"]])
test_y = np.asanyarray(test[["CO2EMISSIONS"]])
pr= regr.predict(test_x)
print("ABSOLUTE MEAN ERROR: %.2f"% np.mean(np.absolute(test_y-pr)))
print("RESIDUAL MEAN SQUARED ERROR: %.2f"% np.mean((test_y-pr)**2))
print("ROOT MEAN SQUARED ERROR : %.2f"% np.sqrt(np.mean(test_y-pr)**2))
print("R SQUARED ERROR: %.2f"% r2_score(test_y,pr) )


import pandas as pd
from sklearn.ensemble import RandomForestClassifier
#from data_profiling import ProfileReport
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report
from lazypredict.Supervised import LazyClassifier

data = pd.read_csv('diabetes.csv') #Đọc dữ liệu

#print(data.describe())
#print(data.info())

#profile = ProfileReport(data, title = 'Diabetes report') # Tạo file chứa đầy đủ thống kê, trực quan dữ liệu trong cùng folder project, TRỰC QUAN HÓA/ THỐNG KÊ DỮ LIỆU
#profile.to_file('diabetes_report.html')

# tách dl ra làm input và output, ở input thì drop cột outcome ở output thì chỉ lấy cột outcome
x = data.drop('Outcome', axis=1)
y = data['Outcome']

# tao train, test tu .csv, lấy 20% data làm test set
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 777)

#Standard scaler: CHUẨN HÓA DỮ LIỆU, biến đổi dữ liệu về cùng thang đo để đảm bảo sự tập trung của mô hình
scaler = StandardScaler()

#scaler.fit(x_train)#tính ĐLC, Kỳ vọng
#scaler.transform(x_train)# biến đổi
x_train = scaler.fit_transform(x_train)# cả hai
x_test = scaler.transform(x_test)

#model selecting (random forrest): huấn luyện mô hình đưa ra dự đoán
model = RandomForestClassifier(random_state=777) #chọn model thủ công, sử dụng các tham số mặc định
params = {
    'n_estimators': [50, 100, 200, 300],
    'criterion': ['gini', 'entropy','log_loss']
}

model = GridSearchCV( # chọn model bằng GridSearchCV, chọn model sau đó duyệt xem tổ hợp tham số nào tốt nhất
    estimator = RandomForestClassifier(random_state=777),
    param_grid = params,
    scoring = 'recall',
    cv = 6, # K-Fold Cross validation, chia dữ liệu thành 6 phần và 6 bộ dữ liệu chạy song song
    verbose = 0 #độ chi tiết các thông số trong quá trình chạy
)

model.fit(x_train, y_train) #đưa mô hình vào huấn luyện bằng tập train
print(model.best_score_) # in ra kết quả tốt nhất sau khi dùng GridSearchCV
print(model.best_params_)
print(model.best_estimator_.feature_importances_) #độ quan trọng của từng biến đầu vào
y_pred = model.predict(x_test) # đem mô hình đi kiểm tra bằng tập input của tập test
print(classification_report(y_test,y_pred))  #in ra kết quả gồm output của test(thực tế), và output dự đoán của model

'''
KẾT QUẢ 
0.5897147147147147 số điểm tốt nhất (ở đây là recall)
{'criterion': 'entropy', 'n_estimators': 50} (tổ hợp tốt nhất)
              precision    recall  f1-score   support

           0       0.81      0.81      0.81       103 (kết quả dự đoán người không bệnh)
           1       0.61      0.61      0.61        51 (người bị bệnh)

    accuracy                           0.74       154
   macro avg       0.71      0.71      0.71       154
weighted avg       0.74      0.74      0.74       154
'''

# clf = LazyClassifier(verbose=0,ignore_warnings=True, custom_metric=None) (CHẠY THỬ TẤT CẢ THUẬT TOÁN CLASSIFIER)
# models,predictions = clf.fit(x_train, x_test, y_train, y_test)

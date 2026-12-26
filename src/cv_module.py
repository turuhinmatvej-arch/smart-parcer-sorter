import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, metrics, svm
from sklearn.model_selection import train_test_split

# класс будет объединять в себе саму модель ИИ и все методы для подготовки картинок
class DigitRecongnizer:
  def __init__(self):
    # gamma=0.001 - параметр ругулирования "чувствительности" модели к мелким деталям пикселя
    self.model = svm.SVC(gamma=0.001)
    # флаг хранит информацию о том, что модель обучена или не обучена (False - не обучена)
    self.is_trained = False
    
    # метод train отвечает за обучение модели на готовом датасете рукописных цифр
  def train(self, save_report_path: str="output/confusion_matrix.png"):
    print("Шаг 1: Обучаем модель распознавать цифры")
    
    # функция load_digits() загружает 1797 черно белых картинок цтфр (от 0 до 9) размерность 8х8
    digits = datasets.load_digits()
    n_samples = len(digits.images)
    print(f"Загружено примерно для обучения {n_samples} шт.")
    
    data_flattened = digits.images.reshape((n_samples, -1))
    print(f"Размерность данных после вытягивания в вектор: {data_flattened.shape}")

    X_train, X_test, y_train, y_test = train_test_split(data_flattened,
                                                        digits.target, 
                                                        test_size=0.3,
                                                        random_state=42)
    # обучаем модель
    self.model.fit(X_train, y_train)
    self.is_trained = True

    y_pred = self.model.predict(X_test)
    
    acc = np.round(metrics.accuracy_score(y_test, y_pred),2)
    print(f"Модель обучена! Точность предсказания {acc * 100}%")
    
    # создаем холст (fig) и областьрисования (ax) размером 6х6 дюймов
    fig,ax = plt.subplots(figsize=(6,6))
    
    # метод from_estimator строит "Матрицу ошибок" - таблицу
    # показывающую какие цифры ИИ путают чаще всего
    metrics.ConfusionMatrixDisplay.from_estimator(
      self.model, X_test, y_test, cmap=plt.cm.Blues, ax=ax
    )
    plt.title("Матрица ошибок ИИ")
    plt.savefig(save_report_path) # сахраняем график в файл
    plt.close()
  
  # превращаем картинку из painta в матрицу 8x8
  def preprocess_paint_image(self, image_path: str) -> np.ndarray:
    print(f"Шаг 2: загрузка и обработка картинок {image_path}")
    
    # функция os.path.exists() проверяет положили файл в нужную папку
    if not os.path.exists(image_path):
      raise FileExistsError(
        f"Файл {image_path} не найдет!"
      )
    
    # функция cv2.imread() загружает картинки с диска в виде массива Numpy
    # флаг cv2.IMREAD_GRAYSCALE сразу переводит цветное фото в оттенок серого (от0 до 255)
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    print(
      f"Исходный размер картинки из Paint: {img_gray.shape}",
      f"Тип данных {img_gray.dtype}"
    )
    
    #Срез матрицы NumPy получаем высоту (h) и ширину (w) и обрезаем по 5% с каждого края,
    # чтобы удалить лучайные рамки или артефакты по краям холста.
    h,w = img_gray.shape
    crop_h, crop_w = int(h * 0.05), int(w*0.05)
    img_cropped = img_gray[crop_h : h - crop_h, crop_w: w - crop_w]
    print(f"размерность после обрезки краёв (срез матрицы): {img_cropped.shape}")

    # векторныя операция numpy : вычитает каждый пиксель из 255
    # В paint фон белый (255) цыфры черный (0) после вычитаение фон станет черным тоесть 0
    # а цифры белые (255) как в обучающем датасете digits

    img_inverted = 255 - img_cropped
    print(
      f"инверсия цветов выполнено менимально яркость  {img_inverted.min()}",
      f"Макс.: {img_inverted.max()}"
    )


    # функция cv2.resize() сжимает картинку до размера 8x8 пикселей 
    # методом итерполяции INTER_AREA лучше всего подходит для уменьшения картинок
    # чтобы линии кисти не порвались
    img_resized = cv2.resize(
      img_inverted, (8,8), interpolation=cv2.INTER_AREA
    )
    print (f"картинка с жата до матрицы 8x8: {img_resized}")

    return img_resized

  # метод очищает матрицу от шума, строит гистрограмму и выдает нам итоговую цифру
  def predict_digit(
      self, img_8x8: np.ndarray,
      save_hist_path: str = "output/histogram.png",
      save_preview_path: str= "output/processed_digit.png"
  )-> int:
    if not self.is_trained:
      raise RuntimeError("Сначала запускаем метод train()")

    print ("ШАГ 3: анализ яркости и предсказания")

    # фцнкция cv2.calHist() - считает сколько пикселей каждого отенка (от 0 до 255)
    # есть на картинке 
    # [img8x8] - картинка [0] номер канала (ч/б) None - без маски [256] - число столбцов
    # [0,256] - диапозон 

    hist = cv2.calcHist([img_8x8], [0], None, [256], [0,256])

    plt.figure (figsize=(6,3))
    plt.plot (hist, color="blue")
    plt.axvline(50, color="red", linestyle = "--", label="Порог отсеченый шум")
    plt.title(" Гистрограма яркости пикселей")
    plt.legend()
    plt.savefig(save_hist_path)
    plt.close()
    print(f"гистрограмма яркости пикселей в : {save_hist_path}")

    #  Функция np.where (условия, если_да, если_нет) выполняет бинаризации/ очистку по порогу:
    # все пиксели ярче 50 оставляем как есть а все что темнее (серый шум сжатия) обнуляем
    cleaned_img = np.where (img_8x8 > 50, img_8x8, 0)

    # маштабализирование: переводим яркость из диапазона [0,255] в диапазон [0,16]
    # потому что именно в такой шкале записаны  цифры в датасет load_digits().
    scaled_img = (cleaned_img/255) * 16

    plt.figure(figsize=(3,3))
    plt.imshow(scaled_img, cmap="gray")
    plt.title("глазами нейросети  8x8")
    plt.axis ("off")
    plt.savefig (save_preview_path)
    plt.close()
    print(f"Итоговый вид цифры для нейросети сохоанен в: {save_preview_path}")

    # разворачиваем матрицу 8x8 в плоский вектор  (1 строка)
    vector_64 = scaled_img.reshape(1,-1)

    prediction = self.model.predict(vector_64)[0]
    return int(prediction)

d = DigitRecongnizer()

d.train()

if __name__ == "__main__":
  os.makedirs ("output", exist_ok=True)
  bot = DigitRecongnizer()
  bot.train()
  matrix_8x8 = bot.preprocess_paint_image("input/img6.png")
  digit = bot.predict_digit (matrix_8x8)
  print (f"ИИ думает что на картинке нарисована цифра: {digit}")

from collections import Counter
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

class WaybillaAnalyzer():
    def __init__ (self):
        # функция nltk.downloand() загружает лингвистические базы данных (правила пунктуации)

        for resource in ["punkt", "punkt_tab","stopwords", "wordnet"]:
            nltk.download (resource,  quiet=True)

        # создаем множество английских стоп-слов
        self.stop_words = set(stopwords.words ("english"))
        # создаем обЪект лемматизатор, который будет искать начальные формы слов
        self.lemmatizer = WordNetLemmatizer()

# считаем все строки из текстового файла в список
    def load_waybills_from_file (self, file_path: str) -> list [str]:
        print (f"\n--- [NLP: Шаг 1] чтение файла: {file_path} ---")
        if not os.path.exists (file_path):
            raise FileNotFoundError (f"Файл {file_path} не найден!")

        with open (file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]

            print (f"Загружено строк: {len(lines)}")
            return lines
        # очищаем одну накладную от знаков, стоп слов и приводим к базовой форме
    def clean_single_text (self , text: str, verbose: bool=False) -> list [str]:
        sentence = sent_tokenize (text) # делит абзац на список предложений по точкам и восклицательным знаком
        raw_tokens = []
        for s in sentence:
                # функция word_tokenize() - разрезает предложение на список слов и знаков припитание
            raw_tokens.extend (word_tokenize(s))

        if verbose:
            print (f"1. токены: {raw_tokens}")

        # фильтрация в генераторе списка
        # t.lower () not in self.stop_words - отсеивает слова паразиты ("and", "with", "for")
        no_stope = [
            t.lower () for t in raw_tokens if t.isalpha() and t.lower() not in self.stop_words
        ]
        if verbose:
            print (f"2. Без знаков и стоп-слов: {no_stope}")

            # self.lemmatizer.lemmatize(w) - приводим слово к начальной форме
        lemmas = [self.lemmatizer.lemmatize(w) for w in no_stope]

        if verbose:
                print (f"3. Лемма (словарная форма): {lemmas}")
        return lemmas

    # подсчитывает частоту слов и вычисляет матрицу выжности TF-IDF
    def analyze_all (self, document: list [str], 
                    save_csv_path: str = "output/waybills_tfidf.csv") -> pd.DataFrame:
        print ("[NLP: ШАГ 2]очистка и расчет TF-IDF")
        first_lammas = self.clean_single_text(document[0], verbose=True)

        # создаем объект Counter для подсчет повторений слов (мешок слов)
        # Метод most_common (3) возвращает 3 самых частых слова
        print (f"Топ 3 слова (мешок слов): {Counter(first_lammas).most_common(3)}")

        # очищаем все накладные и склеиваем слова обратно в строки через пробел с помощью метода join
        cleaned_corpus = [
            "".join (self.clean_single_text(doc)) for doc in document
        ]
        vectorizer = TfidfVectorizer(use_idf=True)

        tgidf_matrix = vectorizer.fit_transform(cleaned_corpus)

        df_tfidf = pd.DataFrame(
            tgidf_matrix.toarray(),
            index= [f"GRKGJHG_ {1+1}" for i in range(len(document))],
            columns=vectorizer.get_feature_names_out()
        ).round (2)

        df_tfidf.to_csv (save_csv_path)
        return df_tfidf

if __name__ == "__main__":
    nlp = WaybillaAnalyzer()
    docs = nlp.load_waybills_from_file("input/waybills.txt")
    # nlp.clean_single_text (docs[0], verbose=True)
    table = nlp.analyze_all(docs)
    print ("Таблица TF-IDF", table)


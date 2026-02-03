import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

print("Wczytywanie danych z plików .npy...")
X_train = np.load("/content/X_train_A.npy")
y_train = np.load("/content/y_train_A.npy")
X_val = np.load("/content/X_test_A.npy")
y_val = np.load("/content/y_test_A.npy")

print(f"Dane załadowane: Train={X_train.shape}, Val={X_val.shape}")

def build_model_for_part_A(input_shape=(512, 512, 3)):

    """
    VGG16 to sieć, która wygrała konkursy rozpoznawania obrazów. My nie budujemy jej od zera, tylko
    bierzemy "gotowy mózg", który już wie, jak wyglądają krawędzie, kształty i tekstury (bo uczył się na
    milionie zdjęć imagenet).

    ustawiamy 'include_top' na wartość False ponieważ nasz problem badawczy to liczenie tłumu
    dlatego: fc1, fc2 oraz predictions musiało przestać dla nas robić znaczenie
    """

    vgg = tf.keras.applications.VGG16(include_top=False, weights='imagenet', input_shape=input_shape)
    vgg.trainable = True

    """
    Tutaj odcinamy model po 'block4_conv3', robimy to z 3 powodów:

    1. Sieci neuronowe działają jak lejek. Każda warstwa MaxPooling zmniejsza obraz o połowę.
       Wejście: 512x512, Po Block 1: 256x256, Po Block 2: 128x128, Po Block 3: 64x64, 
       Po Block 4: 32x32 (gdybyśmy poszli dalej)

       Zatrzymując się na poziomie 'block4_conv3' (który jest przed poolingiem czwartego bloku), 
       pracujemy na mapie 64x64. Dlaczego to ważne? Bo jeśli obrazek jest zbyt mały (np. 32x32), 
       to małe głowy ludzi, które mają po kilka pikseli, po prostu "znikają" – model nie ma 
       fizycznie miejsca, żeby je narysować. 64x64 to najmniejszy rozmiar, który wciąż pozwala odróżnić 
       od siebie ludzi w gęstym tłumie.

    2. Filtry w sieciach splotowych uczą się hierarchicznie: Początkowe warstwy (Block 1-2): Widzą krawędzie, 
       kropki i kolory. To za mało – model myliłby głowę z kamieniem lub liściem. Środkowe 
       warstwy (Block 3-4): Zaczynają rozpoznawać złożone kształty: owale, struktury przypominające twarze, 
       ramiona. To jest idealne do liczenia ludzi. Końcowe warstwy (Block 5): Szukają całych 
       obiektów (np. "cały samochód"). W gęstym tłumie rzadko widać całego człowieka, więc te 
       filtry są tu bezużyteczne.

    3. Gdybyśmy ucięli model wcześniej (np. na Block 2), mielibyśmy świetną rozdzielczość (256x256), ale 
       model byłby "głupi" – nie odróżniałby głowy od innego okrągłego przedmiotu. Gdybyśmy ucięli model 
       później (np. na Block 5), model byłby bardzo "mądry", ale miałby fatalną rozdzielczość (32x32 lub 16x16) i 
       nie wiedziałby dokładnie, gdzie stoją ludzie. Wybierając block4_conv3 bierzemy co najlepsze z obu światów:
       mamy już filtry, które "rozumieją", jak wygląda człowiek oraz jeszcze wystarczająco dużo pikseli, żeby 
       ich precyzyjnie policzyć.
    """

    x = vgg.get_layer('block4_conv3').output

    """
    Teraz wchodzimy w 'decoder' w naszym modelu cały pipeline jednak działa tak:

    1. Ekstrakcja Cech (VGG16 Frontend):
        Proces: Model bazowy VGG16 analizuje surowy obraz .jpg (wejście 512x512). Punkt odcięcia: Zatrzymujemy 
        się na warstwie block4_conv3. To "złoty środek": obraz jest już zmniejszony do 64x64, co daje nam filtry 
        o wysokim poziomie zrozumienia obiektów (wiedzą, jak wygląda człowiek), ale wciąż zachowujemy wystarczającą 
        rozdzielczość przestrzenną, by nie zgubić pozycji poszczególnych osób. Wynik: Tensor (None, 64, 64, 512), 
        czyli "książka o 512 stronach", gdzie każda strona opisuje inną cechę wizualną.
    2. Agregacja Kontekstu (Dilated Backend – Pętla for):
        Zadanie: Warstwy te mają dwa cele: stopniowe "odchudzanie" danych (redukcja filtrów z 512 do 64) oraz 
        drastyczne zwiększenie pola widzenia (Receptive Field). Mechanizm Dylatacji (Dilated Convolutions): Zamiast 
        standardowego splotu (o dylatacji 1), stosujemy dylatację na poziomie 2 i 4. Nasz filtr o rozmiarze 3x3 
        dosłownie "rozczapierza palce" – co ważne, nie zwiększamy przy tym liczby wag (nadal trenujemy tylko 9 punktów), 
        ale drastycznie zwiększamy zasięg pola widzenia: do poziomu 7x7 przy dylatacji 2 oraz aż 15x15 przy dylatacji 4.
        Dlaczego to kluczowe? Dzięki temu model unika "wizji tunelowej". Widząc mały, beżowy owal, filtr dylatacyjny 
        posiada wystarczająco szeroki kontekst, by dostrzec ramiona czy sąsiadujące głowy. Pozwala to sieci odróżnić 
        człowieka od obiektów o podobnym kształcie (np. okrągłych kamieni w tle) oraz poprawnie ocenić gęstość tłumu bez 
        użycia agresywnych warstw Pooling. Uniknięcie Poolingu w tej części modelu jest kluczowe, ponieważ klasyczne 
        zmniejszanie obrazu nieodwracalnie zniszczyłoby rozdzielczość przestrzenną, sprawiając, że pojedyncze piksele 
        reprezentujące głowy ludzi w oddali po prostu by zniknęły. Rola Batch Normalization (BN): Wprowadzenie 
        warstw BN po każdym splocie dylatacyjnym było punktem zwrotnym projektu. Działają one jak 
        "filtr stabilizujący" – normalizują wartości płynące z "rozczapierzonych" filtrów, zapobiegając ich nadmiernej 
        ekscytacji (tzw. Internal Covariate Shift). Dzięki temu model nie "pływa" w obliczeniach i potrafi zachować 
        matematyczny rygor. BN stabilizuje rozkład wag w każdej warstwie, dzięki czemu sieć uczy się szybciej.
        
        Moglibyśmy zastosować zwykłą projekcję liniową, aby zredukować liczbę kanałów, ale hierarchiczny 
        Backend dylatacyjny sprawdza się tutaj lepiej. Dzięki temu proces redukcji wymiarowości z 512 do 64 kanałów nie jest stratny. Zamiast odrzucać 
        informacje, dokonujemy ich syntezy i destylacji. Każda kolejna warstwa w pętli łączy proste cechy wizualne z VGG w 
        złożone koncepty gęstości tłumu, jednocześnie wykorzystując dylatację do wzbogacenia każdego kanału o kontekst 
        przestrzenny z szerokiego pola widzenia
    """

    for filters, dilation in [(512, 2), (512, 2), (512, 2), (256, 4), (128, 4), (64, 4)]:
        x = layers.Conv2D(filters, (3, 3), padding='same', dilation_rate=dilation)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)

    """
    3. Generowanie Mapy Gęstości (Output Layer):
        Prasowanie (Conv2D 1x1): Warstwa Conv2D(1, (1, 1)) wykonuje ostateczną syntezę. Bierze 64 wyselekcjonowane 
        cechy z każdego punktu i "sprasowuje" je do jednej wartości. Wynik: Tensor (64, 64, 1). To jest nasza surowa 
        mapa gęstości. Jasne punkty (rozmyte plamy Gaussa) oznaczają obecność ludzi, a ciemne – tło. Zależność: Każda 
        wartość w tej mapie odpowiada przewidywanej liczbie osób w danym fragmencie obrazu.
    """

    x = layers.Conv2D(1, (1, 1), padding='same')(x)
    x = layers.Activation('relu')(x)

    """
    4. Rekonstrukcja Rozmiaru (UpSampling):
        Proces: UpSampling2D(size=(8, 8), interpolation='bilinear') powiększa wygenerowaną mapę z poziomu 64x64 z 
        powrotem do wejściowego wymiaru 512x512.
        
        Interpolacja Bilinearna: Nie jest to zwykłe powielenie bloków pikseli (tzw. nearest neighbor), które stworzyłoby 
        "schodki", ale inteligentne wygładzanie wartości między punktami. Dzięki temu otrzymujemy estetyczną, płynną 
        mapę gęstości, która wizualnie przypomina rozkłady Gaussa.
        
        Finalny cel i spójność matematyczna: Przywrócenie pełnego wymiaru 512x512 jest kluczowe z dwóch powodów. Po 
        pierwsze, pozwala na precyzyjne nałożenie mapy (overlay) na oryginalne zdjęcie w celu weryfikacji, czy "górki" 
        gęstości pokrywają się z głowami ludzi. Po drugie, zapewnia to spójność matematyczną podczas treningu: model 
        uczy się na etykietach (Ground Truth) o wymiarze 512x512, więc wyjście sieci musi mieć ten sam format. Sumując 
        wszystkie wartości na tak zrekonstruowanej mapie (total_count = np.sum(output_map)), otrzymujemy ostateczną 
        liczbę osób, która dzięki wysokiej rozdzielczości jest znacznie mniej podatna na błędy wynikające z kwantyzacji 
        małych obiektów
    """

    output = layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(x)

    return models.Model(inputs=vgg.input, outputs=output)

model = build_model_for_part_A()

"""
doucz się tego

Funkcja Straty – MSE (Mean Squared Error): 
    Kwadrat błędu średniego pełni rolę surowego nauczyciela geometrii. Ponieważ błąd jest podnoszony do kwadratu, MSE 
    drastycznie karze model za nawet niewielkie przesunięcia "górek" gęstości względem etykiet. Wymusza to na sieci nie 
    tylko podanie poprawnej liczby osób, ale przede wszystkim idealne odwzorowanie ich lokalizacji przestrzennej. Dzięki 
    temu model uczy się, że postawienie "górki" 10 pikseli obok głowy człowieka jest znacznie gorsze niż narysowanie jej 
    dokładnie tam, gdzie jest człowiek, ale o nieco innej wysokości.

Metryka – MAE (Mean Absolute Error): 
    Średni błąd bezwzględny to nasza miara "biznesowa". Podczas gdy MSE zajmuje się matematyczną precyzją mapy, MAE 
    mówi nam wprost: „Średnio na każdym zdjęciu model myli się o X osób”. Jest to metryka znacznie bardziej odporna na 
    pojedyncze błędy (outliery) i daje nam realny obraz skuteczności systemu w zadaniu liczenia, a nie tylko rysowania 
    mapy.
"""

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
    loss='mse',
    metrics=['mae']
)

train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(300).batch(4)
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(4)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint("model_for_part_A.keras", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True, monitor='val_loss'),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, monitor='val_loss', verbose=1)
]

print("\nRozpoczynanie treningu:")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=callbacks
)

print("\nTrening zakończony!")
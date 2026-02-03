import numpy as np
import cv2
import h5py
import random
import scipy.ndimage as ndimage
from pathlib import Path

datasets_config = {
    "train_A": {
        "h5": Path("/content/drive/MyDrive/part_A/train_data/ground-truth-h5"),
        "img": Path("/content/drive/MyDrive/part_A/train_data/images"),
        "crops": 8
    },
    "test_A": {
        "h5": Path("/content/drive/MyDrive/part_A/test_data/ground-truth-h5"),
        "img": Path("/content/drive/MyDrive/part_A/test_data/images"),
        "crops": 1
    }
}

def resize_density_map(density_map, target_width, target_height):

    """
    Czemu tworzymy całą funkcję do resize naszej density map i czemu nie użyjemy po prostu zwykłego 'cv2.resize' jak
    dla zdjęcja?

    1. Problem: "Rozmycie tłumu":

    Zwykłe skalowanie (cv2.resize) jest zaprojektowane dla estetyki, a nie dla nauki. Gdy powiększamy mapę gęstości,
    algorytm „rozsmarowuje” wartości pikseli.

    Przykład:
    Jeśli mamy jedną osobę (wartość 1.0) na małym obrazku, po powiększeniu ta „masa” rozlewa się na większą
    liczbę pikseli. Bez naszej poprawki suma tych pikseli mogłaby wynieść np. 1.15 lub 0.92.

    Skutek bez poprawki:
    Model uczyłby się, że ludzie „pojawiają się” lub „znikają” tylko dlatego, że zmieniliśmy rozdzielczość zdjęcia.

    2. Rozwiązanie: "Zasada zachowania masy":

    Stosujemy tutaj matematyczną zasadę zachowania całkowitej gęstości.

    old_sum = np.sum(density_map):
    Najpierw robimy „spis ludności”. Liczymy dokładnie, ile osób jest na mapie przed jakąkolwiek
    zmianą (np. 42.5 osoby).

    cv2.resize(...):
    Wykonujemy fizyczne powiększenie. Mapa staje się większa, ale jej suma prawdopodobnie się popsuła.

    resized_map * (old_sum / (np.sum(resized_map) + 1e-9)):

    To jest Normalizacja.

    Obliczamy stosunek:
    Ile powinno być osób / Ile wyszło po resize. Mnożymy każdy piksel przez ten współczynnik. Dzięki temu „naginasz”
    matematycznie nową mapę tak, aby jej suma była identyczna z pierwotną. 1e-9 natomiast, to małe zabezpieczenie przed
    błędem dzielenia przez zero (tzw. epsilon).

    Wyobraźmy sobie, że mapa gęstości to ciasto, a suma osób to liczba rodzynek w środku. Jeśli rozwałkujemy ciasto
    (zrobimy resize), stanie się ono większe i cieńsze. Moja funkcja dba o to, aby mimo rozwałkowania, w całym cieście
    nadal znajdowała się dokładnie ta sama liczba rodzynek. Bez tego 'przeliczenia', nasze ciasto matematycznie mogłoby
    stracić smaku – a model AI dostałby fałszywą informację o liczbie osób.
    """

    old_sum = np.sum(density_map)
    resized_map = cv2.resize(density_map, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    resized_map = resized_map * (old_sum / (np.sum(resized_map) + 1e-9))
    return resized_map

GAUSSIAN_SIGMA = 2.1
def apply_gaussian_filter(density_map, sigma=GAUSSIAN_SIGMA):

    """
    tutaj funkcja 'ndimage.gaussian_filter' działa jako rozmywacz dla naszych kropek o wartości 1 pixela dla każdej
    osoby na obrazie, dla tej funkcji mamy wejście czyli mapę, na której człowiek to tylko jeden biały
    piksel (wartość 1.0) na czarnym tle. później 'ndimage.gaussian_filter' bierze tę "jedynkę" i rozlewa jej wartość
    na sąsiednie piksele zgodnie z krzywą dzwonową (rozładem Gaussa). Po czym dostajemy wyjście czyli górkę gaussa,
    jeżeli chodzi natomiast o parametr 'sigma=GAUSSIAN_SIGMA' to Sigma określa szerokość (promień) Twojej górki.
    jeśli sigma jest mała (np. 1), górka jest bardzo stroma i chuda. Jeśli sigma jest duża, górka jest
    szeroka i łagodna. w Part_B to wygodne ponieważ ludzie nie są aż tak ściśnięci jak w Part_A więc możemy sobie
    pozwolić na trochę swobody, jeżeli operowali byśmy na samej kropcje o wartości 1 pixela to jeżeli model strzelił
    by predykcją 2 piksele obok kropki, błąd jest tak samo duży, jakby strzelił 100 pikseli obok. Model nie wie,
    w którą stronę ma się przesunąć, żeby trafić (tzw. problem zero gradient). z górką gaussa model wie że musi się
    przesunąć w daną stronę dzięki funkcj błędu MSE która mówi, trafiłeś w wartość 0.2, a szukamy 1.0. Aby zwiększyć
    tę wartość, musisz przesunąć się o dwa piksele w lewo, bo tam teren idzie w górę".
    """

    return ndimage.gaussian_filter(density_map, sigma=sigma)

CROP_SIZE = 512
DENSITY_MULTIPLIER = 1000.0
save_path = "/content/"
def process_and_save(name, config):
    print(f"\nPrzetwarzanie: {name} (Sigma: {GAUSSIAN_SIGMA})")

    """
    Tworzymy dwie listy, do których będziemy wrzucać gotowe "produkty". 
    Jedna na obrazki (to co widzi oko), druga na cele/mapy (to co widzi matematyka).
    """

    images_list, targets_list = [], []

    """
    Listujemy wszystkie pliki .h5 z folderu który jest przypisany dla danego 'config["h5"]'
    """

    h5_files = list(config["h5"].glob("*.h5"))

    for h5_path in h5_files:

        """
        Tworzenie pary dla pliku .h5 po przez połączenie ścieżki dl danego 'config["img"]' z (h5_path.stem + ".jpg")
        "h5_path.stem" bierze samą nazwę pliku bez rozszerzenia po kropce
        """

        image_path = config["img"] / (h5_path.stem + ".jpg")

        """
        Walidacja czy plik istnieje jeżeli nie to idziemy do kolejnej iteracji pętli
        """

        if not image_path.exists(): continue

        """
        Otwieramy zdjęcie i przestawiamy w nim kolenjność kolorów ponieważ biblioetka OpenCV dekoduje photo i 
        Automatycznie zamienia kanały miejscami na BGR. A biblioteka tensorflow oraz same modele oczekują standardu RGB
        """

        img = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)

        """
        W tym miejscu odczytujemy surową macierz gęstości zapisaną w formacie HDF5. Zawiera ona matematyczną 
        reprezentację 'prawdy terenowej' (Ground Truth). Macierz ta mapuje współrzędne głów ludzi na siatkę pikseli, co 
        stanowi bazę do dalszego nakładania filtrów Gaussa i tworzenia finalnej mapy gęstości, na której będzie uczył 
        się model
        """

        with h5py.File(h5_path, 'r') as f:
            dane_raw = f['density'][:]

        """
        Tu przypisujemy wysokość i szerokość tej macierzy do 'h' i 'w' ponieważ możliwy jest wyjątek kiedy zdjęcie jest
        za małe i trzeba je poszerzyć żeby było kompatybilne z wejściem do modelu  
        
        height i width są one na 0 i 1 miejscu w dane.shape
        """

        h, w = dane_raw.shape

        if h < CROP_SIZE or w < CROP_SIZE:

            """
            Tutaj sprytnie obliczamy sobie skalę o ile chcemy powiększyć zdjęcie jeżeli jest 
            poniżej wartości 'CROP_SIZE' której będziemy używać aby zrobić wycinek z zdjęcia i 
            z mapy gęstości które będziemy podawać do zdjęcia, działa to tak że np mamy zdjęcie 400x1000.
            Brakuje nam wysokości (512 / 400 = 1.28).Szerokość jest OK (512 / 1000 = 0.512).Wybieramy 
            max, czyli 1.28. Jeśli powiększymy całe zdjęcie 1.28 raza, to wysokość stanie się idealnie równa 
            512, a szerokość jeszcze bardziej urośnie.
            """

            scale = max(CROP_SIZE / h, CROP_SIZE / w)

            """
            Tutaj mnożymy stare wymiary przez naszą skalę. Dodajemy + 1 jako margines bezpieczeństwa.
            """

            new_h, new_w = int(h * scale) + 1, int(w * scale) + 1

            """
            Ta linijka odpowiada za fizyczną zmianę rozdzielczości obrazu .jpg. Używamy jej w sytuacji, gdy oryginalne 
            zdjęcie jest mniejsze niż nasz wymagany rozmiar okna treningowego (512x512 pikseli). Powiększamy obraz tak, 
            aby jego krótszy bok osiągnął minimum 512 pikseli, co umożliwia późniejszy proces wycinania fragmentów 
            (cropping)
            """

            img = cv2.resize(img, (new_w, new_h))

            """
            Robimy resize naszej density map po przez funkcję resize_density_map() aby nie popsuć sumy pixeli 
            """

            dane_raw = resize_density_map(dane_raw, new_w, new_h)

            """
            Nadpisujemy zmienne nowymi poprawionymi 'h' i 'w'
            """

            h, w = dane_raw.shape

        crops_done = 0
        while crops_done < config["crops"]:

            """
            Tutaj losujemy wartość z przedziału (0, [wysokość albo szerokość] - CROP_SIZE), 
            '[wysokość albo szerokość] - CROP_SIZE' pozwoli nam wylosować wartość która będzie bezpieczna 
            która będzie mówić możesz przesunąć ramkę w tym kierunku ale nie dalej niż to, przyjmijmy za 
            przykład np.: wymiary (513 x 1000), 

            Oś Pionowa (Wysokość H = 1000):
            Zakres: random.randint(0, 1000 - 512) czyli random.randint(0, 488).
            Wynik: Dowolna liczba od 0 do 488.
            Załóżmy, że wylosowało top = 200.

            Oś Pozioma (Szerokość W = 513):
            Zakres: random.randint(0, 513 - 512) czyli random.randint(0, 1).
            Wynik: Komputer wylosuje 0 lub 1.
            Jeśli wylosuje 0, ramka zaczyna się na 0. pikselu. Jeśli wylosuje 1, ramka zaczyna się na 1. pikselu.
            Załóżmy, że wylosowało left = 0.
            """

            top, left = random.randint(0, h - CROP_SIZE), random.randint(0, w - CROP_SIZE)

            """
            W tym kroku wykonujemy slicing macierzy, czyli wycinamy fragment mapy gęstości odpowiadający wylosowanemu 
            fragmentowi obrazu. Kluczowe jest zachowanie tych samych współrzędnych dla obu macierzy, co zapewnia 
            idealną synchronizację między cechami wizualnymi (obrazem) a etykietą (liczbą osób w danym miejscu)
            
            'top:top+CROP_SIZE' to zakres pionowy (wysokość).
            
            'left:left+CROP_SIZE' to zakres poziomy (szerokość).
            
            np.: Jeśli top wynosi 100, a CROP_SIZE to 512, to wycinamy piksele od 100 do 612.
            """

            dane_crop_raw = dane_raw[top:top+CROP_SIZE, left:left+CROP_SIZE]

            """
            Jeśli wylosowany fragment jest niemal pusty (nie ma tam ludzi), to w 80% przypadków go odrzucamy (continue).
            
            Dlaczego? 
            Gdybyśmy tego nie zrobili, model dostałby mnóstwo zdjęć nieba, chodników lub ścian. Nauczyłby się świetnie 
            rozpoznawać "pustkę", ale byłby kiepski w liczeniu tłumu. Ten kod wymusza na modelu skupienie się na 
            fragmentach, gdzie faktycznie są ludzie.
            """

            if name == "train_A" and np.sum(dane_crop_raw) < 0.1:
                if random.random() > 0.2: continue

            """
            Użycie metody '.copy()' przy wycinaniu fragmentu obrazu jest niezbędne ze względu na mechanikę działania 
            biblioteki NumPy. Pozwala to na fizyczne odseparowanie wycinka od oryginalnej macierzy zdjęcia. Dzięki 
            temu operacje augmentacji, takie jak odbicie lustrzane, wykonywane są tylko na konkretnym fragmencie i nie 
            wpływają na oryginalne dane, co jest kluczowe przy generowaniu wielu różnych próbek z tego samego obrazu 
            bazowego
            """

            img_crop = img[top:top+CROP_SIZE, left:left+CROP_SIZE].copy()

            """
            Zastosowanie filtra Gaussa dopiero na wyciętym fragmencie obrazu (cropie) jest zabiegiem optymalizacyjnym. 
            Zamiast przetwarzać miliony pikseli oryginalnego zdjęcia o wysokiej rozdzielczości, nakładamy filtr tylko na 
            obszar 512x512, który faktycznie trafia do modelu. Redukuje to czas preprocessingu kilkudziesięciokrotnie, 
            zachowując przy tym pełną informację matematyczną o lokalizacji tłumu
            """

            dane_crop = apply_gaussian_filter(dane_crop_raw)

            """
            Agumentacja do wzbogacenia danych
            """

            if random.random() > 0.5:
                img_crop, dane_crop = cv2.flip(img_crop, 1), cv2.flip(dane_crop, 1)

            """
            To jest moment, w którym "podkręcamy głośność" naszych danych o gęstości. Wcześniej nasze górki Gaussa 
            miały sumę 1.0 (jeden człowiek). To są bardzo małe ułamki w każdym pikselu. Mnożymy to przez 
            nasz DENSITY_MULTIPLIER (zazwyczaj 1000). Dlaczego teraz? Robimy to na samym końcu, żeby wszystkie 
            operacje (resize, flip, crop) odbywały się na czystych wartościach, a dopiero przed samym zapisem do 
            listy zmieniamy je w duże liczby, które modelowi łatwiej będzie "zauważyć" i policzyć błąd.
            """

            images_list.append(img_crop)
            targets_list.append(dane_crop * DENSITY_MULTIPLIER)
            crops_done += 1
    """
    1. astype('float32') – Precyzja obliczeń
        Obrazy wczytane przez OpenCV mają format uint8 (liczby całkowite od 0 do 255). Sieci neuronowe pracują jednak na 
        wagach, które są ułamkami.
    
        Dlaczego to robimy? Konwersja na float32 pozwala na wykonywanie precyzyjnych operacji matematycznych 
        (dzielenie, odejmowanie średniej) bez utraty danych przez zaokrąglanie do liczb całkowitych.
    
    2. X -= [123.68, 116.779, 103.939] – Centrowanie danych (Mean Subtraction)
        Te trzy "magiczne" liczby to średnie wartości kanałów R, G, B wyliczone z milionów zdjęć w zbiorze ImageNet, na 
        którym oryginalnie trenowano sieć VGG16.
    
        Jak to działa? 
        Odejmujemy średnią, aby "wyzerować" tło. Dzięki temu model nie traci energii na analizowanie ogólnego poziomu
        jasności obrazu, a skupia się na różnicach (kontrastach, krawędziach), które definiują głowy i sylwetki ludzi.
    
        Ważne: 
        Zauważ, że odejmujesz je w formacie RGB, co potwierdza, że Twoja wcześniejsza konwersja cv2.cvtColor była 
        niezbędna.
    3. X /= 255.0 – Skalowanie do zakresu [0, 1]
        To jest ostateczne sprowadzenie wartości pikseli do małego zakresu.

        Dlaczego to robimy? Sieci neuronowe najszybciej uczą się, gdy dane wejściowe są małe (bliskie zeru). Gdybyśmy 
        zostawili wartości 255, wagi modelu mogłyby "eksplodować" (stać się zbyt duże), co doprowadziłoby do 
        niestabilności treningu. Po tej operacji Twoje dane są w przedziale zbliżonym do [-0.5, 0.5].
    
    """
    X = np.array(images_list).astype('float32')
    X -= [123.68, 116.779, 103.939]
    X /= 255.0

    """
    1. y = np.expand_dims(..., axis=-1) – Dodawanie kanału
        To jest bardzo ważny techniczny detal. Twoje mapy gęstości dane_crop mają wymiar (512, 512), czyli są 
        macierzami 2D. Jednak sieci neuronowe w TensorFlow (warstwy Conv2D) zawsze oczekują czterech 
        wymiarów: (liczba_zdjęć, wysokość, szerokość, liczba_kanałów).

        Co to robi: 
        expand_dims na osi -1 dodaje ten brakujący wymiar kanału na końcu. Z mapy (512, 512) robi się (512, 512, 1).

        Dlaczego? Bo obrazki X mają 3 kanały (RGB), a mapa gęstości ma 1 kanał (gęstość). Model musi wiedzieć, że 
        to "obrazek z jedną warstwą".
    """

    y = np.expand_dims(np.array(targets_list), axis=-1).astype('float32')
    np.save(f"{save_path}X_{name}.npy", X)
    np.save(f"{save_path}y_{name}.npy", y)
    print(f"Zapisano {name}: {X.shape}")

    avg_count = np.mean([np.sum(t) for t in targets_list]) / DENSITY_MULTIPLIER
    print(f"Zapisano {name}: {X.shape}. Śr. osób: {avg_count:.2f}")

for name, config in datasets_config.items():
    process_and_save(name, config)
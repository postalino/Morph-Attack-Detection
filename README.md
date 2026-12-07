# Morph Attack Detection (MAD)

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-%23D00000.svg?style=for-the-badge&logo=Keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-%235C3EE8.svg?style=for-the-badge&logo=opencv&logoColor=white)
![Google Colab](https://img.shields.io/badge/Colab-F9AB00?style=for-the-badge&logo=googlecolab&color=525252)

Rilevamento di **attacchi di face morphing** con tecniche di Machine Learning e Deep Learning.

Il *morphing* fonde i volti di due persone in un'unica immagine realistica. Se usata in un documento d'identità, una foto morph può far riconoscere come "titolari" entrambe le persone da un sistema di riconoscimento facciale. Il progetto confronta due classificatori (**LBP + SVM** ed **EfficientNetV2-S**), ne spiega le decisioni con **Grad-CAM** e mostra come un rilevatore di morph renda più sicuro un sistema di riconoscimento basato su **FaceNet**, valutandone infine la robustezza ad **attacchi avversari**.

> *Face morphing attack detection: handcrafted features (LBP + SVM) vs. a fine-tuned EfficientNetV2-S CNN, Grad-CAM explainability, a FaceNet-based face verification system hardened with MAD, and an adversarial-attack study.*

📊 [Presentazione del progetto](https://docs.google.com/presentation/d/1-yfGdvXWoD5BI5NDLq10w1Io41wOWotWv0fcinI6cJY/edit#slide=id.p) · 🔗 [Repository originale](https://github.com/TheRoberto2512/Morph-Attack-Detection)

---

## Indice

- [Risultati principali](#risultati-principali)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Come eseguirlo](#come-eseguirlo)
- [Struttura del repository](#struttura-del-repository)
- [Limiti](#limiti)
- [Autori e contributi](#autori-e-contributi)
- [Licenza](#licenza)

## Risultati principali

Risultati sul test set (510 immagini: 245 *bona fide*, 265 *morphed*):

| Modello | Accuracy | Precision | Recall | F1-score | AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| LBP + SVM | 0.937 | 0.924 | 0.958 | 0.941 | 0.94 |
| **LBP + filtro luminosità + SVM** | **0.963** | **0.973** | 0.955 | **0.964** | 0.96 |
| EfficientNetV2-S (fine-tuning) | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 |

Generalizzazione della CNN su **dataset esterni** mai visti in addestramento (percentuale di immagini classificate come morph):

| StyleGAN | OpenCV | WebMorph | FaceMorpher | Volti reali *bona fide* |
|:---:|:---:|:---:|:---:|:---:|
| 99.8% | 96.2% | 98.0% | 86.0% | 0.75% (falsi positivi) |

Sui volti reali la CNN sbaglia solo nello 0.75% dei casi, ma il calo su FaceMorpher indica che le prestazioni dipendono dalla tecnica di morphing (vedi [Limiti](#limiti)).

## Dataset

È stato usato l'[AMSL Face Morph Image Data Set](https://omen.cs.uni-magdeburg.de/disclaimer/index.php): 204 immagini reali (102 neutre e 102 sorridenti) e 2175 morph. Il dataset **non è incluso** nel repository per motivi di licenza.

<img src="img/distribuzione-classi.png" alt="Distribuzione delle classi" width="380">

Il forte sbilanciamento è stato gestito con un approccio misto: **data augmentation** delle immagini reali (flip, luminosità, zoom) e **random undersampling** dei morph, per un totale di 1224 *bona fide* e 1326 *morphed*.

## Pipeline

### 1. Classificatore I: LBP + SVM

Le feature di texture sono estratte con **Local Binary Patterns** (16 punti, raggio 2) e classificate da una **SVM** con kernel RBF, i cui iperparametri sono scelti con GridSearch. Una variante aggiunge una **feature custom sul comportamento della luce** nell'immagine, che migliora l'accuratezza dal 93.7% al 96.3% e la precision dal 92.4% al 97.3%.

<img src="img/risultati-lbp-light-svm.png" alt="Matrice di confusione e ROC di LBP + Light + SVM" width="640">

### 2. Classificatore II: CNN con EfficientNetV2-S

Transfer learning da ImageNet con **fine-tuning** degli ultimi livelli convolutivi e una testa di classificazione dedicata. Gli iperparametri sono ottimizzati con **Keras Tuner**. Le heatmap **Grad-CAM** mostrano su quali regioni del volto si basa il modello.

<img src="img/grad-cam.jpg" alt="Heatmap Grad-CAM" width="520">

<img src="img/dataset-esterni.png" alt="Test su dataset esterni" width="460">

### 3. Componente avanzata: attacco a un sistema di riconoscimento facciale

*È possibile ingannare un sistema di riconoscimento automatico con i morph?*

1. Un sistema di verifica **naive** basato sugli embedding di **FaceNet** (distanza euclidea con soglia calibrata) **accetta 7 morph su 8** come la persona reale.
2. Integrando il rilevatore MAD (Classificatore II) prima della verifica, **tutti i morph vengono respinti**.
3. Un **attacco avversario** basato sul gradiente (perturbazione ε = 0.01, invisibile a occhio nudo) fa crollare la probabilità di morph stimata dalla CNN **dal 100% allo 0.57%**: il rilevatore stesso diventa il punto debole.

<img src="img/soglie-riconoscimento.png" alt="Distribuzione delle distanze e soglie" width="480">

<img src="img/attacco-avversario.jpg" alt="Immagine originale e perturbata" width="480">

## Come eseguirlo

I notebook sono pensati per **Google Colab** con i file salvati su **Google Drive**.

1. Carica tutti i file del repository in **una stessa cartella** di Google Drive, preferibilmente nella home.
2. Apri `settings.json` e inserisci gli ID Google Drive del file zip del dataset (`DATASET_ID`) e del file CSV con le informazioni aggiuntive (`CSV_ID`).
3. Apri un notebook in Colab: al primo avvio ti chiederà il percorso della cartella su Drive, che poi resta memorizzato.
4. Esegui i notebook in ordine numerico.

Il Classificatore II e la Componente avanzata richiedono un modello EfficientNetV2-S già addestrato e salvato su Drive.

## Struttura del repository

| File | Descrizione |
|---|---|
| `01_Analisi_Dataset.ipynb` | Analisi esplorativa del dataset e dei metadati (genere, etnia, età) |
| `02_Pre_Processing.ipynb` | Resize, bilanciamento (augmentation e undersampling) ed export del dataset |
| `03_Classificatore_LBP_SVM.ipynb` | Classificatore I: LBP + SVM, variante con feature di luminosità, tuning |
| `04_Classificatore_CNN.ipynb` | Classificatore II: EfficientNetV2-S, Grad-CAM, tuning, test su dataset esterni |
| `05_Componente_Avanzata.ipynb` | Riconoscimento facciale con FaceNet, integrazione MAD, attacchi avversari |
| `shared_utilities.py` | Funzioni condivise: download, split del dataset, gestione dei file |
| `settings.json` | ID Google Drive per scaricare dataset e CSV |

## Limiti

- **Possibile sovrastima sul test set.** La data augmentation viene applicata prima dello split, quindi varianti della stessa foto reale possono finire sia in training sia in test. Il 100% della CNN va letto con cautela: i test sui dataset esterni danno una stima più realistica della capacità di generalizzare.
- **Dataset ridotto.** Il dataset contiene solo 102 identità reali.
- **Vulnerabilità agli attacchi avversari**, come mostrato nella componente avanzata. Un possibile sviluppo è l'*adversarial training*.

## Autori e contributi

Progetto di gruppo realizzato presso l'Università degli Studi di Cagliari (2024):

- **Roberto A. Usai** ([@TheRoberto2512](https://github.com/TheRoberto2512)): autore del [repository originale](https://github.com/TheRoberto2512/Morph-Attack-Detection)
- **Davide Senette** ([@postalino](https://github.com/postalino))
- **Chiara Scalas** ([@Chiaras97](https://github.com/Chiaras97))

### Il mio contributo (Davide Senette)

- **Classificatore I**: implementazione dell'estrazione delle feature LBP per la SVM e della **feature custom basata sulla luminosità**, che ha portato la variante migliore al 96.3% di accuratezza.
- **Componente avanzata**: prima versione del notebook, con il sistema di riconoscimento facciale e i test di attacco con immagini morph.

## Licenza

Distribuito con licenza [GNU GPL v3](LICENSE), la stessa del repository originale.

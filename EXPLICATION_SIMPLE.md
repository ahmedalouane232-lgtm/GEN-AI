# Explication Ultra-Simple du Projet — *Know When You Don't Know*

Ce document explique tout le projet **avec des mots simples**, sans jargon compliqué, pour tout comprendre en 5 minutes et pouvoir tout expliquer facilement le jour de la démo.

---

## 1. L'idée du projet en une seule phrase

Imaginez **un petit assistant gratuit sur votre ordinateur** :
- Quand on lui pose une **question facile**, il est sûr de lui $\rightarrow$ **il répond tout seul** (rapide et **0 €**).
- Quand on lui pose une **question difficile**, il détecte lui-même qu'il risque de dire une bêtise (*hallucination*) $\rightarrow$ **il passe le relais à une grosse IA experte sur Internet (Gemini API)**.

C'est tout le principe du projet : **« Savoir quand on ne sait pas » (*Know When You Don't Know*)**.

---

## 2. Pourquoi une IA normale "hallucine" ?

Un LLM classique (comme ChatGPT ou un petit modèle local) est programmé pour **toujours écrire une phrase fluide**, même quand il ne connaît pas la réponse. Il invente alors une date, un roi ou une ville avec un ton très sûr de lui : c'est une **hallucination**.

Notre but est de calculer un **score de doute** (appelé **EVSE**) *avant* d'afficher la réponse à l'utilisateur.

---

## 3. Comment fonctionne notre score de doute (EVSE) en 5 étapes simples

Quand l'utilisateur pose une question :

### Étape 1 — Poser 5 fois la question au petit modèle local
Au lieu de demander **1 seule** réponse au petit modèle local (`SmolLM2`), on lui fait générer **5 réponses courtes** (`M = 5`).
Pour chaque réponse, le modèle nous donne aussi sa **probabilité exacte $p(s \mid x)$** (calculée en multipliant la probabilité de chaque mot/token généré, jusqu'au token de fin de phrase `EOS`).

* **Si le modèle sait vraiment** : il répond 5 fois *"Paris"* avec une forte probabilité (ex. `0.80`).
* **S'il devine au hasard** : il donne plusieurs réponses différentes ou avec des probabilités minuscules (ex. `0.001`).

---

### Étape 2 — Regrouper les réponses qui veulent dire la même chose (Modèle NLI)
Parfois le modèle écrit `"george vi"` puis `"King George VI"`. Ce sont des mots différents, mais **c'est le même sens** !
Un petit modèle spécialisé dans le sens des phrases (**NLI — DeBERTa**) compare les réponses entre elles :
1. **Même sens** (`"george vi"` $\Leftrightarrow$ `"george VI"`) $\rightarrow$ mis dans le **même groupe (cluster)** et on additionne leurs probabilités.
2. **Réponse floue vs réponse précise** (`"queen elizabeth"` est plus vague que `"queen elizabeth ii"`) $\rightarrow$ EVSE garde ce lien d'inclusion au lieu de les mélanger aveuglément.

---

### Étape 3 — Calculer la part d'inconnu : « tout ce que le modèle n'a pas dit »
C'est **l'idée clé de l'article scientifique (EACL 2026)** !

Si les 5 réponses observées ont des probabilités dont la somme fait seulement `0.40` (40 %), où sont passés les **60 % restants** (`0.60`) ?
Ils correspondent à **toutes les autres réponses possibles** que le modèle aurait pu sortir si on l'avait interrogé 1 000 fois au lieu de 5 fois !
On appelle cette part restante la **masse non observée** :
$$m(\Theta \mid x) = 1 - \text{somme des probabilités observées}$$

---

### Étape 4 — Pourquoi `EVSE` est plus intelligent que l'ancienne méthode `SE` ?

Regardez cet exemple très simple tiré du papier (**le Sanity Check de l'onglet 2**) :

| Situation | Somme des réponses vues | Part d'inconnu $m(\Theta \mid x)$ | Ancien score **SE** | Nouveau score **EVSE** |
| :--- | :---: | :---: | :---: | :---: |
| **Scénario 1** (assez sûr) | 80 % (`0.8`) | **20 % (`0.2`)** | `1.55 bits` | **`1.83 bits`** |
| **Scénario 2** (très hésitant) | 40 % (`0.4`) | **60 % (`0.6`)** | `1.55 bits` ❌ *(aveugle !)* | **`2.20 bits`** ✅ *(détecte le doute !)* |

* **Pourquoi l'ancien score `SE` se trompe ?** Parce que `SE` divise les probabilités observées pour forcer leur total à faire 100 %. Il **oublie complètement la part d'inconnu** ! Même si le modèle dit une bêtise avec une probabilité minuscule de `0.001`, s'il répète le même sens, `SE` peut afficher `0.00` (zéro doute !).
* **Pourquoi `EVSE` réussit ?** Grâce à la théorie des fonctions de croyance (*Dempster-Shafer*), `EVSE` répartit équitablement la part d'inconnu sur toutes les possibilités (*probabilités pignistiques* $\text{BetP}$), puis calcule l'entropie en bits ($\log_2$). Plus il y a d'inconnu ou de contradictions, plus `EVSE` grimpe !

---

### Étape 5 — La décision d'escalade (Le Seuil $\tau$)
On compare le score `EVSE` à notre **seuil $\tau$** (réglé à `1.25 bits` par défaut, ajustable avec le curseur à gauche dans l'application) :

* **Si `EVSE <= 1.25` (Jauge Verte / Orange)** : le modèle local est confiant $\rightarrow$ on affiche la **réponse locale** (économise un appel API).
* **Si `EVSE > 1.25` (Jauge Rouge)** : le modèle local doute / hallucine $\rightarrow$ on envoie automatiquement la question à **Google Gemini (`gemini-3.5-flash-lite`)** via API et on affiche la réponse de Gemini !

---

## 4. À quoi sert chaque fichier du code ? (En 1 ligne)

* **`app.py`** : L'interface Web visuelle (Streamlit) avec la jauge vert/orange/rouge, les tableaux et le compteur d'appels API économisés.
* **`src/local_llm.py`** : Fait parler le petit modèle local (`SmolLM2`) 5 fois et récupère les probabilités de chaque mot (*log-probs*).
* **`src/nli_clustering.py`** : Utilise le modèle NLI (`DeBERTa`) pour dire si deux réponses veulent dire la même chose ou si l'une englobe l'autre.
* **`src/evse.py`** : Le cerveau mathématique qui calcule `SE`, la part d'inconnu $m(\Theta \mid x)$ et le score `EVSE` en bits.
* **`src/api_llm.py`** : Appelle la grande IA (**Gemini**) en utilisant la clé secrète rangée dans `.env`.
* **`src/assistant.py`** : Le chef d'orchestre qui relie le tout (Modèle local $\rightarrow$ NLI $\rightarrow$ EVSE $\rightarrow$ Local ou Escalade API).
* **`tests/test_sanity_check.py`** : Vérifie que nos formules redonnent exactement les chiffres `1.55`, `1.83` et `2.20` de l'article scientifique.
* **`eval/run_triviaqa.py`** : Teste le modèle local sur **50 questions de culture générale (TriviaQA)** et calcule le score **AUROC** (pour vérifier qu'un EVSE élevé prédit bien une mauvaise réponse).
* **`eval/extension_tradeoff.py`** : **Notre extension binôme** — calcule combien d'appels API on économise et quelle précision on gagne selon le seuil $\tau$ choisi.

---

## 5. Les 4 questions classiques du prof pendant la démo (et quoi répondre)

1. **« Quelle est la différence principale entre SE et EVSE ? »**  
   $\rightarrow$ *« SE normalise les réponses observées à 1 et ignore totalement les réponses non observées. EVSE garde la masse de probabilité non observée $m(\Theta \mid x) = 1 - \sum p(s \mid x)$ ainsi que les liens entre réponses vagues et précises, ce qui permet de détecter quand le modèle a des probabilités très faibles même s'il se répète. »*

2. **« Pourquoi faut-il inclure le token de fin (`EOS`) dans la probabilité d'une réponse ? »**  
   $\rightarrow$ *« Sans le token `EOS`, une phrase courte aurait artificiellement une probabilité plus grande qu'une phrase finie, et la somme des probabilités de toutes les séquences complètes ne ferait pas 1. Avec `EOS`, $1 - \sum p(s \mid x)$ mesure correctement la vraie masse des réponses non observées. »*

3. **« Que se passe-t-il si le modèle génère 5 fois exactement le même mot `"Paris"` avec une probabilité de `0.80` ? »**  
   $\rightarrow$ *« On ne fait pas $5 \times 0.80 = 4.0$ ! Dans l'ensemble des réponses observées $S_{\text{obs}}$, chaque séquence unique n'est comptée qu'une seule fois (`0.80`), donc la masse non observée vaut bien $1 - 0.80 = 0.20$. »*

4. **« Que mesure l'AUROC dans votre évaluation sur 50 questions TriviaQA ? »**  
   $\rightarrow$ *« L'AUROC (entre 0.5 et 1.0) mesure la capacité d'EVSE à distinguer une mauvaise réponse d'une bonne réponse : `0.5` = hasard, `1.0` = détection parfaite des hallucinations. On choisit ensuite le seuil $\tau$ sur la courbe ROC pour capter un maximum d'erreurs tout en économisant le plus possible d'appels API. »*

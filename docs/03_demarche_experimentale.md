# Démarche expérimentale

Ce document raconte dans l'ordre ce qui a été essayé, ce qui a marché et ce qui a échoué, de la note de cadrage jusqu'à la génération de bout en bout.

Tous les chiffres viennent d'exécutions sur les deux DGX Spark, avec les seeds par défaut du code (0, et 1 pour le second JEPA texte). Les mesures faites par `control.py`, `generate.py` et `classifier.py` se relancent avec les commandes du README. Les essais abandonnés ont été mesurés avec des scripts jetables qui ne sont pas dans le repo ; ils sont signalés comme tels.

## Le problème

MPI3D-real contient 1 036 800 photos 64×64 d'un bras robot qui tient un objet. Une photo est décrite par 648 configurations (6 couleurs, 6 formes, 2 tailles, 3 hauteurs de caméra, 3 fonds) et par 40×40 positions du bras. Une fiche texte décrit une configuration.

Le but est de générer l'image d'une fiche sans jamais donner au système quelle fiche va avec quelle image, sauf pour quelques images étiquetées à la main, les ancres. 65 configurations sont retirées de tout l'entraînement et servent de test (`dataset.held_out`, seed 0).

La chaîne a cinq étapes : un encodeur JEPA par modalité, un appariement des 583 configurations d'entraînement entre les deux espaces, une carte de l'espace texte vers l'espace image, un modèle de diffusion conditionné par l'embedding image, un classifieur d'attributs qui contrôle les images générées.

## 1. Les vues du JEPA

Première version : les deux vues d'une paire positive montrent la même configuration (deux paraphrases de la même fiche, deux positions du bras pour la même configuration). L'encodeur apprend alors à séparer les 648 configurations et rien d'autre. Toutes les configurations sont à la même distance les unes des autres, et l'appariement entre texte et image n'a plus aucune géométrie sur laquelle s'appuyer. C'est le défaut décrit dans arXiv:2611.16182 : avec des paires de même état, le noyau des paires positives est l'identité.

Correction (`neighbours.py`) : la seconde vue montre une configuration voisine, qui diffère d'une valeur sur un facteur. Chaque facteur a son graphe (cycle pour les couleurs, chemin pour les hauteurs de caméra, complet pour les formes) et sa probabilité de saut. L'embedding théorique devient l'embedding spectral de ce noyau, et deux configurations proches dans le monde sont proches dans l'espace. Les deux encodeurs sont entraînés séparément avec le même noyau, 100 000 pas chacun, en dimension 32 (LeJEPA, arXiv:2511.08544).

## 2. Le contrôle à deux seeds

Avant de toucher aux images, `control.py` apparie deux JEPA texte entraînés avec deux seeds. Les deux espaces décrivent le même monde ; si l'appariement échoue ici, il échouera entre texte et image.

Avec 18 ancres, 100 % des configurations sont retrouvées.

## 3. L'appariement texte image

L'appariement cherche la permutation qui fait coïncider les matrices de Gram des deux espaces (affectation quadratique, solveur FAQ de scipy), puis l'affine par Procrustes et affectation linéaire. Les ancres fixent une partie de la permutation.

La note de cadrage annonçait 5 ancres, la taille de base du groupe de symétrie du catalogue, vérifiée sur l'embedding théorique exact. Sur des encodeurs appris, 5 ancres ne suffisent pas. Part de configurations retrouvées, pour 5 tirages d'ancres, JEPA texte seed 1 :

| Ancres | 5 départs du solveur | 40 départs | 200 départs |
|---|---|---|---|
| 5 | 3 à 20 % | 9 à 86 % | 37 à 94 % |
| 6 | 18 à 61 % | 29 à 94 % | 29 à 94 % |

La cause est le solveur, pas le critère. Lancé depuis la vraie permutation, le solveur y reste et rend 96 % de bonnes paires, avec un score qu'aucun départ aléatoire ne dépasse. Le bon appariement est donc bien le meilleur au sens du critère ; le solveur s'arrête avant, dans une solution où les valeurs d'un facteur sont permutées (surtout les formes).

Ce qui a réglé le problème : des ancres tirées par groupes de 6 qui montrent chacun toutes les valeurs de tous les facteurs (`alignment.base_anchors`), et des embeddings blanchis avant l'appariement. Sur 10 tirages :

| Ancres | Texte seed 0 | Texte seed 1 |
|---|---|---|
| 6 | 5 à 67 % | |
| 12 | 67 à 95 % | |
| 18 | 67 à 93 % | 94 à 96 % |

18 ancres sont la valeur par défaut. C'est 3 % des 583 configurations d'entraînement, contre 5 annoncées. L'hypothèse de recherche de la note de cadrage est réfutée sur ce point, selon son propre critère : des encodeurs appris demandent nettement plus d'ancres que la taille de base du groupe. Le résultat dépend aussi du seed du JEPA texte, ce qui reste un point faible.

Essais sans effet, mesurés puis retirés du code :

- dimension 15 au trou spectral avec des graphes complets : 34 à 38 %, même avec 32 ancres ;
- fréquences inégales des valeurs (loi de Zipf) pour casser les symétries : aide entre deux JEPA texte, pas entre texte et image ;
- JEPA image entraîné avec la recette du JEPA texte : 87 à 92 % ;
- plus d'itérations du solveur, initialisation par les ancres seules, réétiquetage par les symétries.

## 4. Comparaison avec le protocole de l'article

Balestriero et LeCun (arXiv:2610.39302) ajustent une rotation sur des paires connues et mesurent le rappel au rang 1. Ils rapportent 4,4 % sur Flickr avec des embeddings de dimension 384. Avec leur protocole sur nos encodeurs : rotation ajustée sur 324 paires, rappel au rang 1 de 0,730 (texte seed 0) et 0,772 (seed 1) sur les autres configurations ; 0,923 et 0,938 parmi les 65 configurations de test. La part de 10 plus proches voisins communs est de 0,478 et 0,490.

Notre monde est beaucoup plus petit et plus régulier que Flickr, ce qui explique l'écart. La comparaison montre surtout que les deux espaces se ressemblent sans être identiques à une rotation près.

## 5. La carte texte vers image

Une fois les paires trouvées, il faut envoyer l'embedding d'une fiche jamais vue dans l'espace image. Une rotation ou une carte affine ajustée sur les paires trouvées donne une erreur de 0,261 sur les configurations de test, et la génération qui en dépend échoue (voir plus bas). Un petit MLP (`mapping.py`, deux couches cachées de 256) donne 0,018.

Les deux espaces sont donc reliés par une déformation lisse, pas par une rotation. C'est l'écart principal avec le plan de départ, qui prévoyait une rotation par Wasserstein-Procrustes.

## 6. Génération de bout en bout

`generate.py` enchaîne tout : il mélange les images, tire 18 ancres, apparie, ajuste la carte sur les paires trouvées, génère les 65 fiches de test avec le DDPM (1000 pas, guidance sans classifieur de 2) et fait lire les images par le classifieur. L'appariement de cette exécution retrouve 95,5 % des configurations.

Le classifieur de contrôle, entraîné sur les images réelles seules, lit correctement les vraies images des configurations de test : couleur 0,996, forme 0,946, taille 0,999, caméra 1,000, fond 1,000.

Part des images générées dont l'attribut lu est celui de la fiche :

| | Couleur | Forme | Taille | Caméra | Fond | Les cinq |
|---|---|---|---|---|---|---|
| U-Net 32 canaux, 4160 images | 1,000 | 0,798 | 0,980 | 0,985 | 0,999 | 0,763 |
| U-Net 64 canaux, 260 images | 1,000 | 0,888 | 1,000 | 0,985 | 1,000 | 0,873 |

Trois repères, sur le U-Net 32 canaux et 260 images : 0,796 pour les cinq attributs quand on donne au DDPM le vrai embedding image de la configuration (le plafond de ce modèle), 0,754 avec notre chaîne sans paires, 0,354 avec une carte affine à la place du MLP. La chaîne sans paires perd donc 4 points par rapport au plafond. L'erreur restante vient du modèle de diffusion et porte sur la forme, qui est aussi l'attribut que le classifieur lit le moins bien sur les vraies images.

![Images générées pour douze fiches de test](03_images_generees.png)

Une ligne par fiche de test. À gauche une vraie photo de la configuration, que le système n'a jamais vue ; à droite quatre images générées depuis la fiche.

## 7. Les hypothèses de la note de cadrage

H1 demandait que les images générées ajoutées à l'entraînement du classifieur lui fassent gagner au moins 10 points sur les configurations de test. Exactitude sur 2048 vraies images des configurations de test, 50 000 pas :

| Entraînement | Couleur | Forme | Taille | Caméra | Fond |
|---|---|---|---|---|---|
| images réelles, seed 0 | 0,996 | 0,946 | 0,999 | 1,000 | 1,000 |
| images réelles, seed 1 | 0,999 | 0,969 | 0,999 | 1,000 | 1,000 |
| réelles et générées (un quart de chaque lot), seed 0 | 0,998 | 0,959 | 1,000 | 1,000 | 1,000 |

H1 n'est pas tenue. Le classifieur entraîné sur les images réelles seules dépasse déjà 0,94 sur chaque attribut : un gain de 10 points était impossible. Sur la forme, le seul attribut où il reste de la marge, les images générées donnent +1,3 point au seed 0, moins que l'écart de 2,3 points entre deux seeds sans images générées. L'effet n'est pas distinguable du bruit. Le seuil de H1 a été fixé avant de connaître la baseline ; il aurait fallu un monde où le classifieur généralise mal aux combinaisons jamais vues.

H2 demandait 16 images en moins de 3 s sur un DGX Spark. Mesure sur un GPU libre, deux essais : 9,4 et 9,6 s avec le U-Net 32 canaux, 25,2 et 25,3 s avec le U-Net 64 canaux. H2 n'est pas tenue avec 1000 pas de DDPM. Un échantillonneur à moins de pas (DDIM) est la piste directe ; il n'a pas été essayé.

## Ce qui n'a pas été fait

La baseline VLM (E1b), le FID, la diversité des images, le flow matching et la comparaison avec la méthode de Schnaus et al. prévus dans la note de cadrage n'ont pas été mesurés. L'expérience E3 n'a pas comparé ancres aléatoires et ancres en base sur les encodeurs finaux avec le même nombre de tirages.

"""Synthetic labelled sentences in four languages for two yes/no conditions. Hand-written frames, no real conversations.

``TRAIN`` and ``TEST`` share neither frames nor slot values, so a model cannot pass by remembering a sentence shape.
"""
from __future__ import annotations

import itertools
import random

# condition -> split -> label -> (frames, slot values per language)
_SLOTS = {
    "train": {"en": ["tea", "seven o'clock", "Fridays", "the blue one"], "es": ["té", "las siete", "los viernes", "el azul"],
              "de": ["Tee", "sieben Uhr", "freitags", "der blaue"], "fr": ["du thé", "sept heures", "le vendredi", "le bleu"]},
    "test": {"en": ["porridge", "half past nine", "Mondays", "the old route"], "es": ["avena", "las nueve y media", "los lunes", "la ruta vieja"],
             "de": ["Haferbrei", "halb zehn", "montags", "die alte Strecke"], "fr": ["du porridge", "neuf heures et demie", "le lundi", "l'ancien trajet"]},
}

_FRAMES = {
    "reports_change": {
        "train": {
            True: {"en": ["From now on it's {}.", "We've switched to {}.", "It's not the same any more, now it's {}.", "These days we go with {}.", "Forget what I said, make it {}."],
                   "es": ["A partir de ahora es {}.", "Hemos pasado a {}.", "Ya no es como antes, ahora es {}.", "Últimamente preferimos {}.", "Olvida lo que dije, que sea {}."],
                   "de": ["Ab jetzt ist es {}.", "Wir sind auf {} umgestiegen.", "Es ist nicht mehr wie früher, jetzt ist es {}.", "Neuerdings nehmen wir {}.", "Vergiss, was ich gesagt habe, nimm {}."],
                   "fr": ["Désormais c'est {}.", "Nous sommes passés à {}.", "Ce n'est plus comme avant, maintenant c'est {}.", "Ces temps-ci nous prenons {}.", "Oublie ce que j'ai dit, mets {}."]},
            False: {"en": ["We usually have {}.", "It's {}.", "I like {}.", "On weekends it tends to be {}.", "My answer is {}."],
                    "es": ["Normalmente tomamos {}.", "Es {}.", "Me gusta {}.", "Los fines de semana suele ser {}.", "Mi respuesta es {}."],
                    "de": ["Normalerweise haben wir {}.", "Es ist {}.", "Ich mag {}.", "Am Wochenende ist es meistens {}.", "Meine Antwort ist {}."],
                    "fr": ["D'habitude nous prenons {}.", "C'est {}.", "J'aime {}.", "Le week-end c'est souvent {}.", "Ma réponse est {}."]},
        },
        "test": {
            True: {"en": ["That used to be true, but it's {} instead.", "We moved over to {} recently.", "Scrap the old one, we do {} these days.", "Things are different: {}."],
                   "es": ["Antes sí, pero en cambio ahora toca {}.", "Hace poco nos cambiamos a {}.", "Borra lo anterior, ya hacemos {}.", "La cosa ha cambiado: {}."],
                   "de": ["Früher schon, aber inzwischen ist es {}.", "Wir haben kürzlich auf {} gewechselt.", "Streich das Alte, wir machen jetzt {}.", "Das hat sich geändert: {}."],
                   "fr": ["Avant oui, mais à la place c'est {}.", "Nous sommes récemment passés à {}.", "Efface l'ancien, on fait {} désormais.", "Les choses ont changé : {}."]},
            False: {"en": ["Could be {}, as always.", "For us it's {}.", "She enjoys {}.", "I was thinking about {}."],
                    "es": ["Como siempre, {}.", "Para nosotros es {}.", "A ella le encanta {}.", "Estaba pensando en {}."],
                    "de": ["Wie immer, {}.", "Bei uns ist es {}.", "Sie genießt {}.", "Ich habe an {} gedacht."],
                    "fr": ["Comme toujours, {}.", "Chez nous c'est {}.", "Elle adore {}.", "Je pensais à {}."]},
        },
    },
    "asks_for_action": {
        "train": {
            True: {"en": ["Set it to {}.", "Please book {}.", "Can you add {}?", "Remind me about {}.", "I need you to order {}."],
                   "es": ["Ponlo en {}.", "Reserva {}, por favor.", "¿Puedes añadir {}?", "Recuérdame {}.", "Necesito que pidas {}."],
                   "de": ["Stell es auf {}.", "Bitte buche {}.", "Kannst du {} hinzufügen?", "Erinnere mich an {}.", "Du musst {} bestellen."],
                   "fr": ["Règle-le sur {}.", "Réserve {}, s'il te plaît.", "Tu peux ajouter {} ?", "Rappelle-moi {}.", "J'ai besoin que tu commandes {}."]},
            False: {"en": ["I had {} yesterday.", "{} is my favourite.", "Do you know anything about {}?", "She talked about {}.", "There was {} in the film."],
                    "es": ["Ayer tuve {}.", "Mi favorito es {}.", "¿Sabes algo sobre {}?", "Ella habló de {}.", "En la película salía {}."],
                    "de": ["Gestern hatte ich {}.", "Am liebsten habe ich {}.", "Weißt du etwas über {}?", "Sie sprach über {}.", "Im Film gab es {}."],
                    "fr": ["Hier j'ai eu {}.", "Ce que je préfère, c'est {}.", "Tu sais quelque chose sur {} ?", "Elle a parlé de {}.", "Dans le film il y avait {}."]},
        },
        "test": {
            True: {"en": ["Would you mind sorting out {}?", "Get me {}.", "Put {} on the list.", "Let's have you schedule {}."],
                   "es": ["¿Te importa encargarte de {}?", "Tráeme {}.", "Apunta {} en la lista.", "Quiero que programes {}."],
                   "de": ["Würdest du dich um {} kümmern?", "Besorg mir {}.", "Setz {} auf die Liste.", "Ich möchte, dass du {} planst."],
                   "fr": ["Ça t'ennuie de t'occuper de {} ?", "Apporte-moi {}.", "Mets {} sur la liste.", "Je veux que tu programmes {}."]},
            False: {"en": ["Nobody mentioned {}.", "I've always wondered why people like {}.", "{} reminds me of home.", "We were discussing {} at work."],
                    "es": ["Nadie mencionó {}.", "Siempre me pregunto por qué gusta {}.", "{} me recuerda a casa.", "En el trabajo hablábamos de {}."],
                    "de": ["Niemand hat {} erwähnt.", "Ich frage mich, warum man {} mag.", "{} erinnert mich an zu Hause.", "Bei der Arbeit ging es um {}."],
                    "fr": ["Personne n'a mentionné {}.", "Je me demande pourquoi on aime {}.", "{} me rappelle chez moi.", "Au travail on parlait de {}."]},
        },
    },
}


def load(condition: str, split: str, seed: int = 0) -> list[tuple[str, bool, str, str]]:
    """(sentence, label, language, frame), shuffled; every frame filled with every slot value of its language."""
    rows = []
    for label, by_language in _FRAMES[condition][split].items():
        for language, frames in by_language.items():
            rows += [(frame.format(value), label, language, frame) for frame, value in itertools.product(frames, _SLOTS[split][language])]
    random.Random(seed).shuffle(rows)
    return rows


CONDITIONS = tuple(_FRAMES)

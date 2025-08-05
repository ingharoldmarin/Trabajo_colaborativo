import nltk
from nltk.tokenize import wordpunct_tokenize
from nltk import pos_tag, ne_chunk


def ensure_nltk_resource(name):
    try:
        nltk.data.find(name)
    except LookupError:
        nltk.download(name, quiet=False)


ensure_nltk_resource('taggers/averaged_perceptron_tagger')  
ensure_nltk_resource('taggers/averaged_perceptron_tagger_eng')  
ensure_nltk_resource('chunkers/maxent_ne_chunker')
ensure_nltk_resource('corpora/words')


texto = (
    "Somos Ana García, Luis Pérez y María López, estudiantes de ingeniería de software. "
    "Este proyecto colaborativo utiliza procesamiento de lenguaje natural para automatizar "
    "la identificación de los integrantes y generar una introducción enriquecida."
)


tokens = wordpunct_tokenize(texto)

try:
    pos_tags = pos_tag(tokens)
except LookupError as e:
    print("Advertencia: no se pudo hacer POS tagging debido a:", e)
    pos_tags = [(t, None) for t in tokens]


entidades = ne_chunk(pos_tags) if any(tag for _, tag in pos_tags if tag) else None


print("Texto original:\n", texto, "\n")
print("Tokens (wordpunct_tokenize):\n", tokens, "\n")
print("POS tags:\n", pos_tags, "\n")
print("Entidades nombradas (árbol):\n", entidades, "\n")

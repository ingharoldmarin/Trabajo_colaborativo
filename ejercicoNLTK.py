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
    "Hola, mi nombre es Adela Silva Gaitan, tengo 29 años, soy instructora SENA del programa de articulación con la media, en el programa Recursos humanos en el municipio de Villeta Cundinamarca. En mis tiempos libres me gusta leer, dormir y compartir con mis seres queridos."
    "Hola, mi nombre es Mauricio Vélez, tengo 48 años y soy Ingeniero de Sistemas.  Actualmente, me desempeño como instructor del programa de Articulación del SENA con la Educación Media, del Centro de la Innovación, la Agroindustria y la Aviación.  Dentro de mis pasatiempos favoritos está la Fotografía y los VideoJuegos."
    "Hola, mi nombre es Harold Marin, tengo 29 años y soy Ingeniero de Software.  Actualmente, me desempeño como instructor del programa de Articulación del SENA con la Educación Media, del Centro de la Innovación, la Agroindustria y la Aviación.  Dentro de mis pasatiempos favoritos estálos VideoJuegos."
    "Hola soy Haddy Moreno, tengo la edad de Cristo, soy ingeniera de sistemas, actualmente me desempeño como instructora Sena en el tecnólogo en Adso, mi hobby es bailar en especial Danza afrocolombiana"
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

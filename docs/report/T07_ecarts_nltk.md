# T07 - Écarts tokenize() vs NLTK (100 phrases)

Phrases identiques : 31/100 ; phrases avec écart : 69/100.

NLTK = `NLTKWordTokenizer` (le tokenizer interne de `word_tokenize`), appliqué en minuscules, avec `` et '' ramenés à " . Les données `punkt` n'étant pas téléchargeables ici, on n'utilise pas `sent_tokenize` : chaque ligne est déjà une phrase unique, donc le résultat est identique à `word_tokenize`.

## Causes des écarts

| Cause | Phrases | Explication |
|---|---|---|
| contractions | 39 | NLTK (convention Penn Treebank) sépare les contractions : do|n't, it|'s, we|'re, ca|n't, wo|n't, gon|na. Ici on les GARDE entières (don't, it's), comme l'exige le ticket. |
| apostrophe_typographique | 1 | NLTK ne reconnaît pas l'apostrophe courbe ’ (don|’|t). Ici elle est normalisée en ' avant découpage, donc don’t -> don't. |
| mots_composes_tirets | 7 | NLTK garde d'un bloc les mots liés par - ou / (dog-eat-dog, co-operation, 3-page, a/b). Ici - et / sont de la ponctuation, donc isolés : dog - eat - dog. Choix du ticket (ponctuation séparée). |
| nombres_composes | 8 | NLTK garde d'un bloc les nombres avec séparateur : 12/05/2024, 2:30, 3:1, 555-1234, 20-30, 88/100. Ici seuls . et , entre chiffres sont gardés (3.5, 1,000) ; / : - sont de la ponctuation. |
| nombre_colle_suffixe | 8 | NLTK garde un nombre collé à son suffixe (200m, 21st, 1990s, 4b). Ici le nombre est un token et le suffixe un autre (200 | m), car \d+ et \w+ sont deux alternatives distinctes. |
| signes_colles_nombre | 2 | NLTK garde un signe collé au nombre (-5, £20, €30). Ici le signe est un token séparé (- | 5, £ | 20), cohérent avec « ponctuation séparée » (NLTK sépare aussi $ : $ | 200). |
| abreviations_point_final | 7 | NLTK garde le point des abréviations connues (mr., prof., st., pp., mon.-fri.) et d'un mot suivi d'un point en milieu de chaîne (said.). Ici le point est toujours un token séparé, sauf abréviation multi-lettres pointée (u.s., p.m.). |
| ellipse_et_tirets_doubles | 5 | NLTK regroupe ... et -- en un token. Ici chaque caractère de ponctuation est un token (. . . ; - -). |
| url_email | 3 | NLTK garde john.doe, example.com, //example.com/page, id=5 d'un bloc. Ici les points, /, =, ? sont séparés. |

Une phrase peut cumuler plusieurs causes.

## Détail phrase par phrase

**#001** `Don't stop, U.S. 3.5!`  
- mine : `["don't", 'stop', ',', 'u.s.', '3.5', '!']`  
- nltk : `['do', "n't", 'stop', ',', 'u.s.', '3.5', '!']`  
- cause : contractions

**#002** `She said, "I can't believe it."`  
- mine : `['she', 'said', ',', '"', 'i', "can't", 'believe', 'it', '.', '"']`  
- nltk : `['she', 'said', ',', '"', 'i', 'ca', "n't", 'believe', 'it', '.', '"']`  
- cause : contractions

**#004** `It's a well-known fact that e-mail is fast.`  
- mine : `["it's", 'a', 'well', '-', 'known', 'fact', 'that', 'e', '-', 'mail', 'is', 'fast', '.']`  
- nltk : `['it', "'s", 'a', 'well-known', 'fact', 'that', 'e-mail', 'is', 'fast', '.']`  
- cause : contractions, mots_composes_tirets

**#005** `Dr. Smith arrived at 10:30 a.m. yesterday.`  
- mine : `['dr', '.', 'smith', 'arrived', 'at', '10', ':', '30', 'a.m.', 'yesterday', '.']`  
- nltk : `['dr.', 'smith', 'arrived', 'at', '10:30', 'a.m.', 'yesterday', '.']`  
- cause : nombres_composes, abreviations_point_final

**#007** `We can't go; they won't let us.`  
- mine : `['we', "can't", 'go', ';', 'they', "won't", 'let', 'us', '.']`  
- nltk : `['we', 'ca', "n't", 'go', ';', 'they', 'wo', "n't", 'let', 'us', '.']`  
- cause : contractions

**#009** `He's been working for 3 hours and isn't tired.`  
- mine : `["he's", 'been', 'working', 'for', '3', 'hours', 'and', "isn't", 'tired', '.']`  
- nltk : `['he', "'s", 'been', 'working', 'for', '3', 'hours', 'and', 'is', "n't", 'tired', '.']`  
- cause : contractions

**#010** `Wait... what happened here?`  
- mine : `['wait', '.', '.', '.', 'what', 'happened', 'here', '?']`  
- nltk : `['wait', '...', 'what', 'happened', 'here', '?']`  
- cause : ellipse_et_tirets_doubles

**#012** `Visit www.example.com for more details.`  
- mine : `['visit', 'www', '.', 'example', '.', 'com', 'for', 'more', 'details', '.']`  
- nltk : `['visit', 'www.example.com', 'for', 'more', 'details', '.']`  
- cause : url_email

**#013** `I'll call you at 5 o'clock, okay?`  
- mine : `["i'll", 'call', 'you', 'at', '5', "o'clock", ',', 'okay', '?']`  
- nltk : `['i', "'ll", 'call', 'you', 'at', '5', "o'clock", ',', 'okay', '?']`  
- cause : contractions

**#016** `The state-of-the-art model achieved 95.3% accuracy.`  
- mine : `['the', 'state', '-', 'of', '-', 'the', '-', 'art', 'model', 'achieved', '95.3', '%', 'accuracy', '.']`  
- nltk : `['the', 'state-of-the-art', 'model', 'achieved', '95.3', '%', 'accuracy', '.']`  
- cause : mots_composes_tirets

**#017** `They're here, and we're ready!`  
- mine : `["they're", 'here', ',', 'and', "we're", 'ready', '!']`  
- nltk : `['they', "'re", 'here', ',', 'and', 'we', "'re", 'ready', '!']`  
- cause : contractions

**#018** `John's car is faster than Mary's.`  
- mine : `["john's", 'car', 'is', 'faster', 'than', "mary's", '.']`  
- nltk : `['john', "'s", 'car', 'is', 'faster', 'than', 'mary', "'s", '.']`  
- cause : contractions

**#019** `Is this the end? No, it's only the beginning.`  
- mine : `['is', 'this', 'the', 'end', '?', 'no', ',', "it's", 'only', 'the', 'beginning', '.']`  
- nltk : `['is', 'this', 'the', 'end', '?', 'no', ',', 'it', "'s", 'only', 'the', 'beginning', '.']`  
- cause : contractions

**#020** `The meeting is on 12/05/2024 in Room 4B.`  
- mine : `['the', 'meeting', 'is', 'on', '12', '/', '05', '/', '2024', 'in', 'room', '4', 'b', '.']`  
- nltk : `['the', 'meeting', 'is', 'on', '12/05/2024', 'in', 'room', '4b', '.']`  
- cause : nombres_composes, nombre_colle_suffixe

**#021** `Rock 'n' roll never dies.`  
- mine : `['rock', "'", 'n', "'", 'roll', 'never', 'dies', '.']`  
- nltk : `['rock', "'n", "'", 'roll', 'never', 'dies', '.']`  
- cause : contractions

**#024** `The temperature dropped to -5 degrees overnight.`  
- mine : `['the', 'temperature', 'dropped', 'to', '-', '5', 'degrees', 'overnight', '.']`  
- nltk : `['the', 'temperature', 'dropped', 'to', '-5', 'degrees', 'overnight', '.']`  
- cause : signes_colles_nombre

**#026** `Mr. and Mrs. Jones live at 221B Baker Street.`  
- mine : `['mr', '.', 'and', 'mrs', '.', 'jones', 'live', 'at', '221', 'b', 'baker', 'street', '.']`  
- nltk : `['mr.', 'and', 'mrs.', 'jones', 'live', 'at', '221b', 'baker', 'street', '.']`  
- cause : nombre_colle_suffixe, abreviations_point_final

**#029** `The film cost $200M to make, but earned $1.2B.`  
- mine : `['the', 'film', 'cost', '$', '200', 'm', 'to', 'make', ',', 'but', 'earned', '$', '1.2', 'b', '.']`  
- nltk : `['the', 'film', 'cost', '$', '200m', 'to', 'make', ',', 'but', 'earned', '$', '1.2b', '.']`  
- cause : nombre_colle_suffixe

**#031** `Y'all should've known better.`  
- mine : `["y'all", "should've", 'known', 'better', '.']`  
- nltk : `["y'all", 'should', "'ve", 'known', 'better', '.']`  
- cause : contractions

**#033** `Email me at john.doe@example.com today.`  
- mine : `['email', 'me', 'at', 'john', '.', 'doe', '@', 'example', '.', 'com', 'today', '.']`  
- nltk : `['email', 'me', 'at', 'john.doe', '@', 'example.com', 'today', '.']`  
- cause : url_email

**#034** `The 21st century began in 2001.`  
- mine : `['the', '21', 'st', 'century', 'began', 'in', '2001', '.']`  
- nltk : `['the', '21st', 'century', 'began', 'in', '2001', '.']`  
- cause : nombre_colle_suffixe

**#035** `It's 5:45 p.m. and the shop is closing.`  
- mine : `["it's", '5', ':', '45', 'p.m.', 'and', 'the', 'shop', 'is', 'closing', '.']`  
- nltk : `['it', "'s", '5:45', 'p.m.', 'and', 'the', 'shop', 'is', 'closing', '.']`  
- cause : contractions, nombres_composes

**#037** `Don't you think it's time we left?`  
- mine : `["don't", 'you', 'think', "it's", 'time', 'we', 'left', '?']`  
- nltk : `['do', "n't", 'you', 'think', 'it', "'s", 'time', 'we', 'left', '?']`  
- cause : contractions

**#040** `She can't, won't, and shouldn't do it.`  
- mine : `['she', "can't", ',', "won't", ',', 'and', "shouldn't", 'do', 'it', '.']`  
- nltk : `['she', 'ca', "n't", ',', 'wo', "n't", ',', 'and', 'should', "n't", 'do', 'it', '.']`  
- cause : contractions

**#041** `What's up? Not much, just reading.`  
- mine : `["what's", 'up', '?', 'not', 'much', ',', 'just', 'reading', '.']`  
- nltk : `['what', "'s", 'up', '?', 'not', 'much', ',', 'just', 'reading', '.']`  
- cause : contractions

**#042** `The CEO's decision surprised everyone.`  
- mine : `['the', "ceo's", 'decision', 'surprised', 'everyone', '.']`  
- nltk : `['the', 'ceo', "'s", 'decision', 'surprised', 'everyone', '.']`  
- cause : contractions

**#044** `Take the A/B test results into account.`  
- mine : `['take', 'the', 'a', '/', 'b', 'test', 'results', 'into', 'account', '.']`  
- nltk : `['take', 'the', 'a/b', 'test', 'results', 'into', 'account', '.']`  
- cause : mots_composes_tirets

**#046** `Rain or shine, we'll be there.`  
- mine : `['rain', 'or', 'shine', ',', "we'll", 'be', 'there', '.']`  
- nltk : `['rain', 'or', 'shine', ',', 'we', "'ll", 'be', 'there', '.']`  
- cause : contractions

**#047** `It's a dog-eat-dog world.`  
- mine : `["it's", 'a', 'dog', '-', 'eat', '-', 'dog', 'world', '.']`  
- nltk : `['it', "'s", 'a', 'dog-eat-dog', 'world', '.']`  
- cause : contractions, mots_composes_tirets

**#048** `My phone number is 555-1234.`  
- mine : `['my', 'phone', 'number', 'is', '555', '-', '1234', '.']`  
- nltk : `['my', 'phone', 'number', 'is', '555-1234', '.']`  
- cause : nombres_composes

**#050** `"No," he said. "I won't."`  
- mine : `['"', 'no', ',', '"', 'he', 'said', '.', '"', 'i', "won't", '.', '"']`  
- nltk : `['"', 'no', ',', '"', 'he', 'said.', '"', 'i', 'wo', "n't", '.', '"']`  
- cause : contractions, abreviations_point_final

**#052** `Well... maybe tomorrow.`  
- mine : `['well', '.', '.', '.', 'maybe', 'tomorrow', '.']`  
- nltk : `['well', '...', 'maybe', 'tomorrow', '.']`  
- cause : ellipse_et_tirets_doubles

**#053** `The model has 1.5M parameters.`  
- mine : `['the', 'model', 'has', '1.5', 'm', 'parameters', '.']`  
- nltk : `['the', 'model', 'has', '1.5m', 'parameters', '.']`  
- cause : nombre_colle_suffixe

**#054** `Isn't it ironic, don't you think?`  
- mine : `["isn't", 'it', 'ironic', ',', "don't", 'you', 'think', '?']`  
- nltk : `['is', "n't", 'it', 'ironic', ',', 'do', "n't", 'you', 'think', '?']`  
- cause : contractions

**#055** `I've seen it; you haven't.`  
- mine : `["i've", 'seen', 'it', ';', 'you', "haven't", '.']`  
- nltk : `['i', "'ve", 'seen', 'it', ';', 'you', 'have', "n't", '.']`  
- cause : contractions

**#056** `The room is 3.5m x 4m.`  
- mine : `['the', 'room', 'is', '3.5', 'm', 'x', '4', 'm', '.']`  
- nltk : `['the', 'room', 'is', '3.5m', 'x', '4m', '.']`  
- cause : nombre_colle_suffixe

**#058** `Cannot is one word, but can't is a contraction.`  
- mine : `['cannot', 'is', 'one', 'word', ',', 'but', "can't", 'is', 'a', 'contraction', '.']`  
- nltk : `['can', 'not', 'is', 'one', 'word', ',', 'but', 'ca', "n't", 'is', 'a', 'contraction', '.']`  
- cause : contractions

**#060** `Prof. Brown's lecture starts at 9.`  
- mine : `['prof', '.', "brown's", 'lecture', 'starts', 'at', '9', '.']`  
- nltk : `['prof.', 'brown', "'s", 'lecture', 'starts', 'at', '9', '.']`  
- cause : contractions, abreviations_point_final

**#061** `Her score was 88/100 on the exam.`  
- mine : `['her', 'score', 'was', '88', '/', '100', 'on', 'the', 'exam', '.']`  
- nltk : `['her', 'score', 'was', '88/100', 'on', 'the', 'exam', '.']`  
- cause : nombres_composes

**#062** `The store opens Mon.-Fri. at 8.`  
- mine : `['the', 'store', 'opens', 'mon', '.', '-', 'fri', '.', 'at', '8', '.']`  
- nltk : `['the', 'store', 'opens', 'mon.-fri.', 'at', '8', '.']`  
- cause : abreviations_point_final

**#063** `Time flies when you're having fun.`  
- mine : `['time', 'flies', 'when', "you're", 'having', 'fun', '.']`  
- nltk : `['time', 'flies', 'when', 'you', "'re", 'having', 'fun', '.']`  
- cause : contractions

**#064** `Wow, that's amazing: 100% effort!`  
- mine : `['wow', ',', "that's", 'amazing', ':', '100', '%', 'effort', '!']`  
- nltk : `['wow', ',', 'that', "'s", 'amazing', ':', '100', '%', 'effort', '!']`  
- cause : contractions

**#066** `We met in St. Louis last May.`  
- mine : `['we', 'met', 'in', 'st', '.', 'louis', 'last', 'may', '.']`  
- nltk : `['we', 'met', 'in', 'st.', 'louis', 'last', 'may', '.']`  
- cause : abreviations_point_final

**#067** `It's [not] that simple {really}.`  
- mine : `["it's", '[', 'not', ']', 'that', 'simple', '{', 'really', '}', '.']`  
- nltk : `['it', "'s", '[', 'not', ']', 'that', 'simple', '{', 'really', '}', '.']`  
- cause : contractions

**#069** `They said it's "too late".`  
- mine : `['they', 'said', "it's", '"', 'too', 'late', '"', '.']`  
- nltk : `['they', 'said', 'it', "'s", '"', 'too', 'late', '"', '.']`  
- cause : contractions

**#070** `Yes -- I agree with you.`  
- mine : `['yes', '-', '-', 'i', 'agree', 'with', 'you', '.']`  
- nltk : `['yes', '--', 'i', 'agree', 'with', 'you', '.']`  
- cause : ellipse_et_tirets_doubles

**#071** `Tom's friends' parents arrived.`  
- mine : `["tom's", 'friends', "'", 'parents', 'arrived', '.']`  
- nltk : `['tom', "'s", 'friends', "'", 'parents', 'arrived', '.']`  
- cause : contractions

**#072** `He is 6'2" tall and weighs 180 lbs.`  
- mine : `['he', 'is', '6', "'", '2', '"', 'tall', 'and', 'weighs', '180', 'lbs', '.']`  
- nltk : `['he', 'is', "6'2", '"', 'tall', 'and', 'weighs', '180', 'lbs', '.']`  
- cause : nombre_colle_suffixe

**#073** `She wrote a 3-page report.`  
- mine : `['she', 'wrote', 'a', '3', '-', 'page', 'report', '.']`  
- nltk : `['she', 'wrote', 'a', '3-page', 'report', '.']`  
- cause : mots_composes_tirets

**#075** `This costs £20, not €30.`  
- mine : `['this', 'costs', '£', '20', ',', 'not', '€', '30', '.']`  
- nltk : `['this', 'costs', '£20', ',', 'not', '€30', '.']`  
- cause : signes_colles_nombre

**#076** `Gonna wanna gotta -- informal speech.`  
- mine : `['gonna', 'wanna', 'gotta', '-', '-', 'informal', 'speech', '.']`  
- nltk : `['gon', 'na', 'wan', 'na', 'got', 'ta', '--', 'informal', 'speech', '.']`  
- cause : contractions, ellipse_et_tirets_doubles

**#077** `Please don't forget: bring ID, tickets, etc.`  
- mine : `['please', "don't", 'forget', ':', 'bring', 'id', ',', 'tickets', ',', 'etc', '.']`  
- nltk : `['please', 'do', "n't", 'forget', ':', 'bring', 'id', ',', 'tickets', ',', 'etc', '.']`  
- cause : contractions

**#078** `We're at 40.7128 N, 74.0060 W.`  
- mine : `["we're", 'at', '40.7128', 'n', ',', '74.0060', 'w', '.']`  
- nltk : `['we', "'re", 'at', '40.7128', 'n', ',', '74.0060', 'w', '.']`  
- cause : contractions

**#079** `The "best" option isn't always obvious.`  
- mine : `['the', '"', 'best', '"', 'option', "isn't", 'always', 'obvious', '.']`  
- nltk : `['the', '"', 'best', '"', 'option', 'is', "n't", 'always', 'obvious', '.']`  
- cause : contractions

**#080** `It was founded in the 1990s.`  
- mine : `['it', 'was', 'founded', 'in', 'the', '1990', 's', '.']`  
- nltk : `['it', 'was', 'founded', 'in', 'the', '1990s', '.']`  
- cause : nombre_colle_suffixe

**#081** `No way! He didn't actually do that, did he?`  
- mine : `['no', 'way', '!', 'he', "didn't", 'actually', 'do', 'that', ',', 'did', 'he', '?']`  
- nltk : `['no', 'way', '!', 'he', 'did', "n't", 'actually', 'do', 'that', ',', 'did', 'he', '?']`  
- cause : contractions

**#085** `The cat's toys are on the floor.`  
- mine : `['the', "cat's", 'toys', 'are', 'on', 'the', 'floor', '.']`  
- nltk : `['the', 'cat', "'s", 'toys', 'are', 'on', 'the', 'floor', '.']`  
- cause : contractions

**#087** `I can't stand it when it's 100.5 degrees.`  
- mine : `['i', "can't", 'stand', 'it', 'when', "it's", '100.5', 'degrees', '.']`  
- nltk : `['i', 'ca', "n't", 'stand', 'it', 'when', 'it', "'s", '100.5', 'degrees', '.']`  
- cause : contractions

**#088** `Co-operation is key to success.`  
- mine : `['co', '-', 'operation', 'is', 'key', 'to', 'success', '.']`  
- nltk : `['co-operation', 'is', 'key', 'to', 'success', '.']`  
- cause : mots_composes_tirets

**#090** `The report is 10 pp. long.`  
- mine : `['the', 'report', 'is', '10', 'pp', '.', 'long', '.']`  
- nltk : `['the', 'report', 'is', '10', 'pp.', 'long', '.']`  
- cause : abreviations_point_final

**#091** `He didn't call; she wouldn't answer.`  
- mine : `['he', "didn't", 'call', ';', 'she', "wouldn't", 'answer', '.']`  
- nltk : `['he', 'did', "n't", 'call', ';', 'she', 'would', "n't", 'answer', '.']`  
- cause : contractions

**#093** `It is 2:30 pm now.`  
- mine : `['it', 'is', '2', ':', '30', 'pm', 'now', '.']`  
- nltk : `['it', 'is', '2:30', 'pm', 'now', '.']`  
- cause : nombres_composes

**#094** `Don’t use curly apostrophes, they’re tricky.`  
- mine : `["don't", 'use', 'curly', 'apostrophes', ',', "they're", 'tricky', '.']`  
- nltk : `['don', '’', 't', 'use', 'curly', 'apostrophes', ',', 'they', '’', 're', 'tricky', '.']`  
- cause : apostrophe_typographique

**#095** `Let's meet at 3 p.m. in the lobby.`  
- mine : `["let's", 'meet', 'at', '3', 'p.m.', 'in', 'the', 'lobby', '.']`  
- nltk : `['let', "'s", 'meet', 'at', '3', 'p.m.', 'in', 'the', 'lobby', '.']`  
- cause : contractions

**#096** `The ratio is 3:1 in our favor.`  
- mine : `['the', 'ratio', 'is', '3', ':', '1', 'in', 'our', 'favor', '.']`  
- nltk : `['the', 'ratio', 'is', '3:1', 'in', 'our', 'favor', '.']`  
- cause : nombres_composes

**#097** `That's all folks...`  
- mine : `["that's", 'all', 'folks', '.', '.', '.']`  
- nltk : `['that', "'s", 'all', 'folks', '...']`  
- cause : contractions, ellipse_et_tirets_doubles

**#098** `Visit https://example.com/page?id=5 now.`  
- mine : `['visit', 'https', ':', '/', '/', 'example', '.', 'com', '/', 'page', '?', 'id', '=', '5', 'now', '.']`  
- nltk : `['visit', 'https', ':', '//example.com/page', '?', 'id=5', 'now', '.']`  
- cause : url_email, mots_composes_tirets

**#099** `We saw 20-30 birds near the lake.`  
- mine : `['we', 'saw', '20', '-', '30', 'birds', 'near', 'the', 'lake', '.']`  
- nltk : `['we', 'saw', '20-30', 'birds', 'near', 'the', 'lake', '.']`  
- cause : nombres_composes

**#100** `You've got mail, haven't you?`  
- mine : `["you've", 'got', 'mail', ',', "haven't", 'you', '?']`  
- nltk : `['you', "'ve", 'got', 'mail', ',', 'have', "n't", 'you', '?']`  
- cause : contractions

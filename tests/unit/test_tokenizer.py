import unittest

from summarizer.preprocessing.tokenizer import tokenize


class TestTokenize(unittest.TestCase):
    # Critère 1 : cas de test imposé
    def test_cas_du_ticket(self):
        self.assertEqual(
            tokenize("Don't stop, U.S. 3.5!"),
            ["don't", "stop", ",", "u.s.", "3.5", "!"],
        )

    def test_apostrophe_conservee(self):
        self.assertEqual(tokenize("It's John's"), ["it's", "john's"])
        self.assertEqual(tokenize("Don’t"), ["don't"])  # apostrophe typographique

    def test_nombres_conserves(self):
        self.assertEqual(tokenize("42 3.5 1,000.50"), ["42", "3.5", "1,000.50"])

    def test_ponctuation_separee(self):
        self.assertEqual(tokenize("Hi, you (yes) you?!"),
                         ["hi", ",", "you", "(", "yes", ")", "you", "?", "!"])

    def test_point_final_apres_mot_ou_nombre(self):
        self.assertEqual(tokenize("It costs 5."), ["it", "costs", "5", "."])
        self.assertEqual(tokenize("Version 3.5."), ["version", "3.5", "."])

    # Critère 2 : minuscules + aucune chaîne vide
    def test_minuscules_et_pas_de_vide(self):
        for s in ["HELLO World", "  espaces   multiples  ", "\tTab\nNewline", "", "   ", "!!!"]:
            toks = tokenize(s)
            self.assertTrue(all(t and t == t.lower() for t in toks), (s, toks))
            self.assertTrue(all(t.strip() == t for t in toks), (s, toks))

    def test_vide(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("   "), [])


if __name__ == "__main__":
    unittest.main()

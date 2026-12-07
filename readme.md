# YouTube Time Saver:
Evaluator & Summarizer — macOS (Apple Silicon,minimum 16 GB)

Έγγραψα αυτή την εφαρμογή γιατί έχω πολλά Youtube Videos που ο αλγόριθμος μου προτείνει αλλά είμαι επιφυλακτικός να τα δω γιατί είναι μεγάλο χάσιμο χρόνου.
Έτσι, με αυτή την εφαρμογή μπορώ να ζητήσω περίληψη, αν μου κινήσει το ενδιαφέρον να ζητήσω λεπτομερή περίληψη, να κάνω chat για το βίντεο ρωτώντας συγκεκριμένα πράγματα και αν θέλω, να τα κρατήσω όλα σε PDF.
Αρχικά είχα γράψει το ίδιο πέρυσι, όταν ξεκινούσα τις δοκιμές με Whisper για μεταγραφές ηχογραφήσεων σε κείμενο.
Τότε τα μοντέλα έτρεχαν σε servers με κάρτες NVIDIA και ήταν όλα πολύ γρήγορα και ικανά.

Από τα διάφορα που έχω γράψει τον τελευταίο χρόνο, μόνο αυτό ήταν κάτι που χρησιμνοποιήσουσα ξανά και ξανά.

Αλλά, πριν λίγες μέρες χρειάστηκα να περάσω άλλα μοντέλα, και το YouTube Time Saver σταμάτησε να δουλεύει.

Έτσι, αποφάσισα να το κάνω port στο Mac μου, να τρέχει τοπικά, χωρίς να χρειάζεται ξεχωριστούς servers.

Βέβαια, τότε άρχισαν οι εκπτώσεις, το Mac μου έχει μόνο 16 GB RAM και έτσι δεν μπορούσα να χρησιμοποιήσω τα μοντέλα που είχα στους servers.

Με λίγες δοκιμές, διαπίστωσα πως ένα μικρό Whisper και ένα επίσης μικρό QWEN (3B) μπορούσαν να δουλέψουν!
Οπότε εδώ είναι το αποτέλεσμα: ένα self-contained YouTube Time Saver για Mac


Εγκατάσταση:

Ανοίξε το dmg, αντιγράφτε το YTS στo /Applicaitons

##ΠΡΟΣΟΧΗ ΠΡΟΣΟΧΗ!





Welcome — first run

Everything runs locally on this Mac — nothing is uploaded. On your first run the app may need to download what it's missing: the AI model (a few GB) and, if a helper tool isn't already installed, that tool too. These downloads happen once, in the background, and can take a few minutes depending on your connection — progress is shown on the page.

Files are stored in your user folder and reused on every later run.
Whisper (transcription) and the LLM run one at a time to fit in memory.
You can change or shrink the model later in settings.
If a download fails, check your internet connection and try again — nothing was lost.



## Βασικές δυνατότητες

* **Δίκαιη αξιολόγηση clickbait & βαθμολογία αξίας:** Ελέγχει αν ο τίτλος ανταποκρίνεται στο περιεχόμενο χωρίς υπερβολική αυστηρότητα και αποδίδει βαθμολογία αξίας.
* **Map-reduce σε μεγάλα βίντεο:** Για μεγάλες ομιλίες που ξεπερνούν το παράθυρο ενός περάσματος, το κείμενο χωρίζεται σε επικαλυπτόμενα κομμάτια, συμπυκνώνεται και συνδυάζεται ώστε να καλύπτει αρχή, μέση και τέλος.
* **Προαιρετικά Αναλυτική Σύνοψη :** Το κουμπί **📖 Get detailed summary** παράγει εκτενέστερη σύνοψη πάνω στην ήδη αποθηκευμένη απομαγνητοφώνηση (χωρίς να ξανακατεβάζει ή να ξαναμεταγράφει το βίντεο), καταγράφει τον χρόνο της στον πίνακα χρόνων και περιλαμβάνεται στο PDF.
* **Πολλαπλές καρτέλες/παράθυρα:** Μπορείς να βάλεις στην ουρά αιτήματα για περισσότερα από ένα βίντεο, τα οποία θα εκτελεστούν (ένα-ένα για λόγους διαθέσιμης μνήμης, το μοντέλο αφαιρείται όταν τελειώσει ο ρόλος του).
* **Chat με αναζήτηση στο διαδίκτυο & εξαγωγή PDF:** Κάνε ερωτήσεις για το βίντεο με προαιρετική web search (με DuckDuckGo και Wikipedia) και κατέβασε αναφορά.
---
Εγκατάσταση:
Double click on dmg, copy app anywhere, run

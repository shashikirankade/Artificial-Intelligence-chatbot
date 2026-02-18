import javax.swing.*;
import javax.swing.border.EmptyBorder;
import java.awt.*;
import java.awt.event.*;
import java.io.*;
import java.nio.file.*;
import java.text.SimpleDateFormat;
import java.util.*;
import java.util.List;
import java.util.stream.Collectors;

/**
 * ChatbotApp.java
 *
 * Beginner-friendly Java chatbot:
 * - Simple NLP preprocessing (tokenize, lowercase, stopwords)
 * - Multinomial Naive Bayes classifier with Laplace smoothing
 * - Rule-based fallback responses and default FAQ responses
 * - Swing GUI for interactive chatting
 * - Trainable at runtime (add examples), save/load model
 *
 * Single-file application for internship Task 3 (CodeAlpha)
 *
 * Author: ChatGPT (for CodeAlpha internship exercises)
 * Date: 2025
 */
public class ChatbotApp {

    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            ChatbotModel model = ChatbotModel.loadModel("chatbot_model.ser");
            if (model == null) {
                model = ChatbotModel.createDefaultModel();
                model.trainAll();
            }
            new ChatWindow(model);
        });
    }
}

/* =========================
   Chat window (Swing GUI)
   ========================= */
class ChatWindow extends JFrame {
    private JTextArea chatArea;
    private JTextField inputField;
    private JButton sendButton;
    private JButton trainButton;
    private JButton saveButton;
    private JButton loadButton;
    private ChatbotModel model;

    public ChatWindow(ChatbotModel model) {
        this.model = model;
        setTitle("CodeAlpha - Java Chatbot");
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setSize(700, 500);
        setLocationRelativeTo(null);

        // Layout
        JPanel main = new JPanel(new BorderLayout(8, 8));
        main.setBorder(new EmptyBorder(10, 10, 10, 10));
        chatArea = new JTextArea();
        chatArea.setEditable(false);
        chatArea.setLineWrap(true);
        chatArea.setWrapStyleWord(true);
        JScrollPane scroll = new JScrollPane(chatArea);

        JPanel bottom = new JPanel(new BorderLayout(6, 6));
        inputField = new JTextField();
        sendButton = new JButton("Send");
        trainButton = new JButton("Add Q→Intent");
        saveButton = new JButton("Save Model");
        loadButton = new JButton("Load Model");

        JPanel rightBtns = new JPanel(new GridLayout(1, 3, 6, 6));
        rightBtns.add(trainButton);
        rightBtns.add(saveButton);
        rightBtns.add(loadButton);

        bottom.add(inputField, BorderLayout.CENTER);
        bottom.add(sendButton, BorderLayout.EAST);
        bottom.add(rightBtns, BorderLayout.SOUTH);

        main.add(scroll, BorderLayout.CENTER);
        main.add(bottom, BorderLayout.SOUTH);

        add(main);
        setVisible(true);

        // Initial message
        appendBot("Hello! I'm CodeAlpha Chatbot. Ask me questions about the system, courses, or simple math/help. Type 'help' for tips.");

        // Events
        sendButton.addActionListener(e -> handleSend());
        inputField.addActionListener(e -> handleSend());
        trainButton.addActionListener(e -> openTrainDialog());
        saveButton.addActionListener(e -> {
            boolean ok = model.saveModel("chatbot_model.ser");
            appendBot(ok ? "Model saved successfully." : "Failed to save model.");
        });
        loadButton.addActionListener(e -> {
            ChatbotModel loaded = ChatbotModel.loadModel("chatbot_model.ser");
            if (loaded != null) {
                this.model = loaded;
                appendBot("Model loaded successfully.");
            } else {
                appendBot("No saved model found.");
            }
        });
    }

    private void handleSend() {
        String text = inputField.getText().trim();
        if (text.isEmpty()) return;
        appendUser(text);
        inputField.setText("");
        // Get response (in background thread so GUI stays responsive)
        SwingUtilities.invokeLater(() -> {
            String resp = model.getResponse(text);
            appendBot(resp);
        });
    }

    private void appendUser(String u) {
        chatArea.append(timestamp() + " You: " + u + "\n");
        chatArea.setCaretPosition(chatArea.getDocument().getLength());
    }

    private void appendBot(String b) {
        chatArea.append(timestamp() + " Bot: " + b + "\n");
        chatArea.setCaretPosition(chatArea.getDocument().getLength());
    }

    private String timestamp() {
        return "[" + new SimpleDateFormat("HH:mm:ss").format(new Date()) + "]";
    }

    private void openTrainDialog() {
        JDialog d = new JDialog(this, "Add training example (Q -> Intent -> Response)", true);
        d.setSize(500, 350);
        d.setLocationRelativeTo(this);
        JPanel p = new JPanel(new BorderLayout(8, 8));
        p.setBorder(new EmptyBorder(8, 8, 8, 8));
        JTextArea qBox = new JTextArea(4, 40);
        JTextField intentField = new JTextField();
        JTextArea responseBox = new JTextArea(4, 40);

        JPanel center = new JPanel(new GridLayout(6, 1, 6, 6));
        center.add(new JLabel("Example question (user):"));
        center.add(new JScrollPane(qBox));
        center.add(new JLabel("Intent name (e.g., 'greeting', 'faq_price') :"));
        center.add(intentField);
        center.add(new JLabel("Bot response for this intent:"));
        center.add(new JScrollPane(responseBox));

        JButton addBtn = new JButton("Add & Train");
        addBtn.addActionListener(ae -> {
            String q = qBox.getText().trim();
            String intent = intentField.getText().trim();
            String resp = responseBox.getText().trim();
            if (q.isEmpty() || intent.isEmpty() || resp.isEmpty()) {
                JOptionPane.showMessageDialog(d, "Fill all fields.");
                return;
            }
            model.addTrainingExample(intent, q, resp);
            model.trainAll();
            appendBot("New example added & model retrained for intent: " + intent);
            d.dispose();
        });

        p.add(center, BorderLayout.CENTER);
        p.add(addBtn, BorderLayout.SOUTH);
        d.add(p);
        d.setVisible(true);
    }
}

/* =========================
   ChatbotModel: NLP + Naive Bayes
   ========================= */
class ChatbotModel implements Serializable {
    private static final long serialVersionUID = 1L;

    // mapping: intent -> list of training example sentences
    private Map<String, List<String>> examples;
    // mapping: intent -> primary response (can be overridden by adding new responses)
    private Map<String, String> intentResponses;

    // Naive Bayes statistics
    private Map<String, Map<String, Integer>> tokenCounts; // intent -> token -> count
    private Map<String, Integer> totalTokensPerIntent; // intent -> total token count
    private Map<String, Integer> docCountsPerIntent; // intent -> number of training sentences
    private int vocabularySize;

    // global vocab
    private Set<String> vocabulary;

    // stopwords (small common list)
    private static final Set<String> STOPWORDS = new HashSet<>(Arrays.asList(
            "the","is","at","which","on","a","an","and","or","of","in","to","for","with","how","what","when","where","who","why"
    ));

    // fallback generic answers
    private static final String[] GENERIC_FALLBACKS = {
            "Sorry, I didn't understand that. Could you rephrase?",
            "I can help with course info, simple math, or system FAQs. Try: 'what courses are available?'",
            "I don't have an exact answer, but you can ask me to 'add' training examples using the Add Q→Intent button."
    };

    // confidence threshold: if top probability minus second < threshold -> fallback
    private static final double CONFIDENCE_DELTA = 0.7; // tuned for small datasets

    public ChatbotModel() {
        examples = new HashMap<>();
        intentResponses = new HashMap<>();
        tokenCounts = new HashMap<>();
        totalTokensPerIntent = new HashMap<>();
        docCountsPerIntent = new HashMap<>();
        vocabulary = new HashSet<>();
    }

    /* ========== Model creation helpers ========== */

    public static ChatbotModel createDefaultModel() {
        ChatbotModel m = new ChatbotModel();

        // --- greetings
        m.addTrainingExample("greeting", "hello", "Hi! How can I help you today?");
        m.addTrainingExample("greeting", "hi", "Hello! What would you like to know?");
        m.addTrainingExample("greeting", "hey", "Hey there! Ask me anything about the internship or courses.");

        // --- farewell
        m.addTrainingExample("goodbye", "bye", "Goodbye! Best of luck.");
        m.addTrainingExample("goodbye", "see you", "See you soon! Take care.");
        m.addTrainingExample("goodbye", "thank you", "You're welcome! Happy to help.");

        // --- internship info
        m.addTrainingExample("faq_internship_duration", "how long is the internship", "The internship duration varies; check CodeAlpha materials or your onboarding email.");
        m.addTrainingExample("faq_internship_duration", "internship duration", "Internship duration depends on the program; typical durations are 1-3 months.");

        m.addTrainingExample("faq_submission", "how do i submit my task", "Submit your project through the submission form shared in your WhatsApp group, as per instructions.");
        m.addTrainingExample("faq_submission", "submission form", "Use the form link shared in your batch WhatsApp group to submit your project.");

        // --- courses/topics
        m.addTrainingExample("faq_courses", "what topics are covered", "Topics include Java fundamentals, OOP, data structures, multithreading, file I/O, Spring, Hibernate.");
        m.addTrainingExample("faq_courses", "what will i learn", "You will learn core Java, backend basics, and hands-on projects with mentoring.");

        // --- math helper examples (the bot will try to parse simple math queries)
        m.addTrainingExample("math_add", "what is 2 plus 3", "5");
        m.addTrainingExample("math_add", "add 10 and 20", "30");
        m.addTrainingExample("math_sub", "what is 7 minus 2", "5");
        m.addTrainingExample("math_mul", "multiply 6 by 7", "42");
        m.addTrainingExample("math_div", "divide 20 by 4", "5");

        // default responses mapping (intent -> response)
        m.intentResponses.put("greeting", "Hi! How can I help you today?");
        m.intentResponses.put("goodbye", "Goodbye! If you need more help, ask me.");
        m.intentResponses.put("faq_internship_duration", "Check the CodeAlpha program page or contact services@codealpha.tech for exact duration info.");
        m.intentResponses.put("faq_submission", "Submit via the submission form shared in WhatsApp; follow instructions carefully.");
        m.intentResponses.put("faq_courses", "Core topics: Java, OOP, Data Structures, Multithreading, File I/O, Spring, Hibernate.");
        m.intentResponses.put("math_add", "I can add numbers for you. Try typing two numbers with +, e.g., '5 + 3'.");
        m.intentResponses.put("math_sub", "I can subtract numbers. Try '10 - 2' format.");
        m.intentResponses.put("math_mul", "I can multiply numbers. Try '4 * 5'.");
        m.intentResponses.put("math_div", "I can divide numbers. Try '20 / 4'.");

        return m;
    }

    /* ========== Training management ========== */

    public void addTrainingExample(String intent, String sentence, String responseForIntent) {
        examples.computeIfAbsent(intent, k -> new ArrayList<>()).add(sentence);
        // set response if missing or overwrite:
        intentResponses.put(intent, responseForIntent);
    }

    /** Train model from all current examples */
    public void trainAll() {
        tokenCounts.clear();
        totalTokensPerIntent.clear();
        docCountsPerIntent.clear();
        vocabulary.clear();

        for (Map.Entry<String, List<String>> e : examples.entrySet()) {
            String intent = e.getKey();
            List<String> sents = e.getValue();
            docCountsPerIntent.put(intent, sents.size());

            Map<String, Integer> counts = new HashMap<>();
            int totalTokens = 0;
            for (String s : sents) {
                List<String> tokens = preprocess(s);
                for (String t : tokens) {
                    counts.put(t, counts.getOrDefault(t, 0) + 1);
                    totalTokens++;
                    vocabulary.add(t);
                }
            }
            tokenCounts.put(intent, counts);
            totalTokensPerIntent.put(intent, totalTokens);
        }
        vocabularySize = vocabulary.size();
        // if no training examples for an intent, ensure it's present in maps
        for (String intent : examples.keySet()) {
            tokenCounts.putIfAbsent(intent, new HashMap<>());
            totalTokensPerIntent.putIfAbsent(intent, 0);
            docCountsPerIntent.putIfAbsent(intent, 0);
        }
    }

    /* ========== Core: get response ========== */

    public String getResponse(String userInput) {
        // basic rule: if user typed 'help' or 'commands'
        String low = userInput.trim().toLowerCase();
        if (low.equals("help") || low.equals("commands")) {
            return "You can ask about internship, submissions, courses. Try: 'how do I submit my task' or math like '5 + 6'. Use Add Q→Intent to teach the bot.";
        }

        // Quick math parsing (regex) - priority over ML
        Optional<String> math = tryMath(userInput);
        if (math.isPresent()) return math.get();

        // ML classification
        ClassificationResult cr = classify(userInput);

        // If confidence is low, fallback to rule-based matching (keywords) and generic responses
        if (!isConfident(cr)) {
            String ruleResp = ruleBasedFallback(userInput);
            if (ruleResp != null) return ruleResp;
            // else generic fallback
            return GENERIC_FALLBACKS[new Random().nextInt(GENERIC_FALLBACKS.length)];
        }

        // Return the intent response (if available)
        String intent = cr.topIntent;
        String resp = intentResponses.get(intent);
        if (resp != null) return resp;

        // If no response mapped, just return a default with predicted intent
        return "I think you asked about: " + intent + ". (No canned response available.)";
    }

    // Determines confidence: top log-prob - second log-prob >= threshold
    private boolean isConfident(ClassificationResult cr) {
        if (cr == null) return false;
        if (cr.secondLogProb == Double.NEGATIVE_INFINITY) return true; // only one class
        double delta = cr.topLogProb - cr.secondLogProb;
        // Convert delta (log space) into a pseudo-confidence measure in [0..1]
        // We use sigmoid-like scaling: confidence = 1 - e^{-delta}
        double conf = 1.0 - Math.exp(-Math.abs(delta));
        return conf >= CONFIDENCE_DELTA;
    }

    private String ruleBasedFallback(String userInput) {
        // Some keyword-based quick answers (system emails, contact, website)
        String u = userInput.toLowerCase();
        if (u.contains("email") || u.contains("contact") || u.contains("services@") || u.contains("whatsapp")) {
            return "For official contact: services@codealpha.tech or WhatsApp +91 8052293611. Website: codealpha.tech";
        }
        if (u.contains("upload") || u.contains("github") || u.contains("git")) {
            return "Upload your source code to GitHub in a repository named 'CodeAlpha_ProjectName' and post the link as instructed.";
        }
        if (u.contains("certificate") || u.contains("completion")) {
            return "Certificates are issued after completing minimum required tasks. Check internship instructions for eligibility.";
        }
        if (u.contains("topics") || u.contains("subjects") || u.contains("what will i learn")) {
            return intentResponses.getOrDefault("faq_courses", "We cover Java fundamentals, OOP, data structures, multithreading, file I/O and frameworks.");
        }
        // nothing matched
        return null;
    }

    /* ========== Classification (Naive Bayes) ========== */
    private ClassificationResult classify(String sentence) {
        List<String> tokens = preprocess(sentence);
        if (tokens.isEmpty()) return null;

        double bestLogProb = Double.NEGATIVE_INFINITY;
        double secondLogProb = Double.NEGATIVE_INFINITY;
        String bestIntent = null;

        // calculate prior as log(docCount / totalDocs)
        int totalDocs = docCountsPerIntent.values().stream().mapToInt(Integer::intValue).sum();
        if (totalDocs == 0) return null;

        for (String intent : docCountsPerIntent.keySet()) {
            double logPrior = Math.log((docCountsPerIntent.getOrDefault(intent, 0) + 1.0) / (totalDocs + docCountsPerIntent.size())); // add-one smoothing on prior
            double logLikelihood = 0.0;
            Map<String, Integer> counts = tokenCounts.getOrDefault(intent, Collections.emptyMap());
            int totalTokens = totalTokensPerIntent.getOrDefault(intent, 0);
            for (String t : tokens) {
                int count = counts.getOrDefault(t, 0);
                // Laplace smoothing for token probability
                double tokenProb = (count + 1.0) / (totalTokens + vocabularySize + 1.0);
                logLikelihood += Math.log(tokenProb);
            }
            double logPosterior = logPrior + logLikelihood;
            if (logPosterior > bestLogProb) {
                secondLogProb = bestLogProb;
                bestLogProb = logPosterior;
                bestIntent = intent;
            } else if (logPosterior > secondLogProb) {
                secondLogProb = logPosterior;
            }
        }
        return new ClassificationResult(bestIntent, bestLogProb, secondLogProb);
    }

    /* ========== Preprocessing & utils ========== */

    // Very simple tokenizer: split on non-word, lowercase, remove stopwords, remove short tokens
    private List<String> preprocess(String s) {
        String[] raw = s.toLowerCase().split("[^a-z0-9]+");
        List<String> toks = new ArrayList<>();
        for (String tok : raw) {
            if (tok.isEmpty()) continue;
            if (STOPWORDS.contains(tok)) continue;
            if (tok.length() <= 1) continue;
            toks.add(tok);
        }
        return toks;
    }

    // Basic math parsing: supports expressions like "5 + 3", "what is 5+3", "add 5 and 3"
    private Optional<String> tryMath(String input) {
        String s = input.replaceAll("[?,]", "").trim();
        // direct arithmetic operators
        if (s.matches(".*\\d+\\s*[-+/*]\\s*\\d+.*")) {
            // extract first expression
            String expr = s.replaceAll(".*?(\\d+\\s*[-+/*]\\s*\\d+).*", "$1");
            try {
                double res = evalSimple(expr);
                if (Math.floor(res) == res) return Optional.of(String.valueOf((long) res));
                return Optional.of(String.valueOf(res));
            } catch (Exception e) {
                return Optional.empty();
            }
        }
        // word-based add/subtract
        if (s.toLowerCase().matches(".*add\\s+\\d+\\s+(and|&)?\\s*\\d+.*") ||
            s.toLowerCase().matches(".*sum\\s+of\\s+\\d+\\s+and\\s+\\d+.*")) {
            String nums = s.replaceAll(".*?(\\d+).*?(\\d+).*", "$1,$2");
            String[] parts = nums.split(",");
            try {
                long a = Long.parseLong(parts[0]);
                long b = Long.parseLong(parts[1]);
                return Optional.of(String.valueOf(a + b));
            } catch (Exception e) { return Optional.empty(); }
        }
        // no math
        return Optional.empty();
    }

    // Evaluate very simple expression "a op b"
    private double evalSimple(String expr) throws Exception {
        String cleaned = expr.replaceAll("\\s+", "");
        char op = 0;
        int idx = -1;
        for (int i = 0; i < cleaned.length(); i++) {
            char c = cleaned.charAt(i);
            if (c == '+' || c == '-' || c == '*' || c == '/') {
                op = c;
                idx = i;
                break;
            }
        }
        if (idx < 0) throw new Exception("No op");
        double a = Double.parseDouble(cleaned.substring(0, idx));
        double b = Double.parseDouble(cleaned.substring(idx + 1));
        switch (op) {
            case '+': return a + b;
            case '-': return a - b;
            case '*': return a * b;
            case '/': return a / b;
            default: throw new Exception("Unknown op");
        }
    }

    /* ========== Persistence ========== */

    public boolean saveModel(String filename) {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(filename))) {
            oos.writeObject(this);
            return true;
        } catch (IOException e) {
            e.printStackTrace();
            return false;
        }
    }

    public static ChatbotModel loadModel(String filename) {
        Path p = Paths.get(filename);
        if (!Files.exists(p)) return null;
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(filename))) {
            Object obj = ois.readObject();
            if (obj instanceof ChatbotModel) return (ChatbotModel) obj;
            return null;
        } catch (IOException | ClassNotFoundException e) {
            e.printStackTrace();
            return null;
        }
    }

    /* ========== Helpers & small classes ========== */

    private static class ClassificationResult {
        String topIntent;
        double topLogProb;
        double secondLogProb;

        ClassificationResult(String topIntent, double topLogProb, double secondLogProb) {
            this.topIntent = topIntent;
            this.topLogProb = topLogProb;
            this.secondLogProb = secondLogProb;
        }
    }
}

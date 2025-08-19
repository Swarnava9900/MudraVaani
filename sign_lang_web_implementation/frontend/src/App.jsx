import './App.css';
import React, { useEffect, useRef, useState } from 'react';

function App() {
  const lastWordRef = useRef("");
  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [displayWord, setDisplayWord] = useState(""); // state for button text

  useEffect(() => {
    if (!voiceEnabled) {
      setDisplayWord("🔊 Enable Voice");
      return;
    }

    const evtSource = new EventSource("http://127.0.0.1:5000/predictions");

    evtSource.onmessage = (event) => {
      const word = event.data;
      console.log("Predicted:", word);

      if (word && word !== lastWordRef.current) {
        lastWordRef.current = word;
        setDisplayWord(word); // update button text with recognized word

        let msg = new SpeechSynthesisUtterance(word);
        msg.rate = 1;
        msg.pitch = 1;
        window.speechSynthesis.cancel(); 
        window.speechSynthesis.speak(msg);
      }
    };

    return () => evtSource.close();
  }, [voiceEnabled]);

  return (
    <div className="App" style={{ textAlign: 'center' }}>
      <h1>Sign Language Translator</h1>
      <p>Please allow camera access to start the translation.</p>

      <button onClick={() => setVoiceEnabled(!voiceEnabled)}>
        {voiceEnabled ? displayWord || "Listening..." : "🔊 Enable Voice"}
      </button>

      <img
        src="http://127.0.0.1:5000/video_feed"
        alt="Live Sign Language Translation"
        style={{ width: '100%', maxWidth: '800px', border: '2px solid #ccc' }}
      />
    </div>
  );
}

export default App;

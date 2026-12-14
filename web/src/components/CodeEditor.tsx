import Editor, { loader, type OnMount } from '@monaco-editor/react';
import * as monaco from 'monaco-editor';
import EditorWorker from 'monaco-editor/editor/editor.worker?worker';
import { useRef } from 'react';

// Bundle Monaco locally instead of loading it from a CDN, so the app works offline.
self.MonacoEnvironment = { getWorker: () => new EditorWorker() };
loader.config({ monaco });

let completionsRegistered = false;

// Autocomplete for the engine's Algorithm API (names from the engine thread's draft).
const API_WORDS: [string, string][] = [
  ['set_start_date', 'set_start_date(${1:2023}, ${2:1}, ${3:1})'],
  ['set_end_date', 'set_end_date(${1:2023}, ${2:12}, ${3:31})'],
  ['set_cash', 'set_cash(${1:100_000})'],
  ['add_equity', 'add_equity("${1:SPY}")'],
  ['add_option', 'add_option("${1:SPY}", lambda c: c.dte_between(${2:20}, ${3:50}).strikes_around(${4:15}))'],
  ['market_order', 'market_order(${1:symbol}, ${2:quantity})'],
  ['limit_order', 'limit_order(${1:symbol}, ${2:quantity}, ${3:limit_price})'],
  ['buy', 'buy(${1:strategy}, ${2:1})'],
  ['sell', 'sell(${1:strategy}, ${2:1})'],
  ['liquidate', 'liquidate()'],
  ['log', 'log(${1:message})'],
  ['plot', 'plot("${1:chart}", "${2:series}", ${3:value})'],
  ['portfolio', 'portfolio'],
  ['expiry_nearest_dte', 'expiry_nearest_dte(${1:30})'],
  ['iron_condor', 'iron_condor(${1:chain}, ${2:expiry}, put_delta=${3:-0.16}, call_delta=${4:0.16}, wing=${5:5})'],
  ['straddle', 'straddle(${1:chain}, ${2:expiry}, ${3:strike})'],
  ['strangle', 'strangle(${1:chain}, ${2:expiry}, ${3:put_strike}, ${4:call_strike})'],
  ['vertical_spread', 'vertical_spread(${1:chain}, ${2:expiry}, ${3:long_strike}, ${4:short_strike}, ${5:right})'],
  ['nearest_delta', 'nearest_delta(${1:0.30}, OptionRight.${2:CALL}, ${3:expiry})'],
  ['option_positions', 'option_positions()'],
  ['buying_power', 'buying_power()'],
  ['combo_market_order', 'combo_market_order(${1:legs}, ${2:1})'],
  ['get_parameter', 'get_parameter("${1:name}", ${2:default})'],
  ['set_benchmark', 'set_benchmark("${1:SPY}")'],
  ['portfolio_greeks', 'portfolio_greeks()'],
  ['on_assignment', 'on_assignment(self, contract, quantity):\n    ${1:pass}'],
  ['on_order_event', 'on_order_event(self, order):\n    ${1:pass}'],
  ['on_end', 'on_end(self):\n    ${1:pass}'],
];

export default function CodeEditor({
  value,
  onChange,
  onRun,
  onSave,
  fontSize = 13,
  readOnly = false,
  height = '100%',
}: {
  value: string;
  onChange?: (v: string) => void;
  onRun?: () => void;
  onSave?: () => void;
  fontSize?: number;
  readOnly?: boolean;
  height?: string | number;
}) {
  const handlers = useRef({ onRun, onSave });
  handlers.current = { onRun, onSave };
  const mount: OnMount = (editor, m) => {
    editor.addCommand(m.KeyMod.CtrlCmd | m.KeyCode.Enter, () => handlers.current.onRun?.());
    editor.addCommand(m.KeyMod.CtrlCmd | m.KeyCode.KeyS, () => handlers.current.onSave?.());
    if (!completionsRegistered) {
      completionsRegistered = true;
      m.languages.registerCompletionItemProvider('python', {
        provideCompletionItems: (model: monaco.editor.ITextModel, position: monaco.Position) => {
          const word = model.getWordUntilPosition(position);
          const range = new m.Range(position.lineNumber, word.startColumn, position.lineNumber, word.endColumn);
          return {
            suggestions: API_WORDS.map(([label, insertText]) => ({
              label,
              kind: m.languages.CompletionItemKind.Method,
              insertText,
              insertTextRules: m.languages.CompletionItemInsertTextRule.InsertAsSnippet,
              detail: 'quantdb',
              range,
            })),
          };
        },
      });
    }
  };
  return (
    <Editor
      height={height}
      language="python"
      theme="vs-dark"
      value={value}
      onChange={(v) => onChange?.(v ?? '')}
      onMount={mount}
      options={{
        fontSize,
        minimap: { enabled: false },
        readOnly,
        scrollBeyondLastLine: false,
        tabSize: 4,
        automaticLayout: true,
        padding: { top: 8 },
      }}
    />
  );
}

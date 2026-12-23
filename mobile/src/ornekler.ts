// Python disi diller icin ornek kodlar: data/processed_cok_dil/test.jsonl (DroidCollection test
// bolumu) icinden etiketi bilinen kisa kodlar; temizlenmis halleriyle (normalizeMulti ciktisi).
// Her ornegin kayit kimligi ve kaynagi (insan ya da uretici model ailesi) yaninda yazili.
import type { CLang } from './normalizeMulti';

export const ORNEKLER: Record<CLang, { ai: string; insan: string }> = {
  java: {
    // java_4686114efcc8 (java:droid:qwen)
    ai: "public String createMatchKey(Instance instance) {\n    if (instance.getMatchKey() != null) {\n        return instance.getMatchKey();\n    }\n\n    var matcher = \"MatchKey:\"\n            + instance.getTitle()\n            + instance.getDateOfPublication()\n            + instance.getPhysicalDescription();\n    return matcher.replaceAll(\"\\\\W\", \"\");\n}\n",
    // java_c22a8eead206 (java:human)
    insan: "public Options conf(final String key, final String value) {\n            if (exclusiveConfKeyActions.containsKey(key)) {\n                exclusiveConfKeyActions.get(key).invoke(value);\n            } else {\n                jobConfig.put(key, value);\n            }\n            return this;\n        }\n",
  },
  javascript: {
    // javascript_497940a2541a (javascript:droid:gpt-4o)
    ai: "function stringifyParams(obj) {\n    const params = new URLSearchParams();\n    for (const [key, value] of Object.entries(obj)) {\n        params.append(key, value);\n    }\n    return params.toString();\n}\n",
    // javascript_04f1e862dd6e (javascript:human)
    insan: "Meteor.methods({\n  deleteAccount: function(userId) {\n    if (this.userId === userId) {\n      return Meteor.users.remove({\n        _id: this.userId\n      });\n    }\n  }\n});\n",
  },
  cpp: {
    // cpp_ae7e581b0f5a (cpp:droid:01-ai)
    ai: "class Solution {\npublic:\n    int flipLights(int n, int presses) {\n        if(presses == 0) return 1;\n        if(n == 1) return 2;\n        if(n == 2 && presses == 1) return 3;\n        if(n == 2) return 4;\n        if(presses == 1 || presses == 3) return 4;\n        if(presses == 2) return 7;\n        return 8;\n    }\n};\n",
    // cpp_ce86b6bfa6fa (cpp:human)
    insan: "bool Watchdog::IsAlive()\n{\n    tRioStatusCode localStatus = NiFpga_Status_Success;\n    bool alive = m_fpgaWatchDog->readStatus_Alive(&localStatus);\n    wpi_setError(localStatus);\n    return alive;\n}\n",
  },
};

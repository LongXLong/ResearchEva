/**
 * Initial workspace state. Task data comes only from backend assessment APIs.
 */
export const evaluation = {
  id: "",
  name: "No assessment task selected",
  status: "Not started",
  progress: 0,
  createdAt: "",
  assets: [],
  modules: [
    { id: "intake", number: "01", name: "Artifact intake", status: "queued", detail: "Waiting for an assessment task" },
    { id: "novelty", number: "02", name: "Idea Novelty Assessment", status: "queued", detail: "Waiting for an assessment task" },
    { id: "fidelity", number: "03", name: "Code Fidelity Assessment", status: "queued", detail: "Waiting for an assessment task" },
    { id: "effectiveness", number: "04", name: "Idea Effectiveness Assessment", status: "queued", detail: "Waiting to run" },
    { id: "report", number: "05", name: "Integrated safety assessment report", status: "queued", detail: "Waiting for archiving" },
  ],
  scores: [],
};

export const evidence = [];

export const stageTabs = {
  intake: ["Material inventory", "Parsing results"],
  novelty: ["Retrieval and extraction", "Research Landscape", "Novelty findings"],
  fidelity: ["Capability Block judgments", "Source evidence", "Discrepancies", "Fidelity findings"],
  effectiveness: ["Validation requirements", "Reported experiments", "Execution results", "Effectiveness findings"],
  report: ["Overall assessment", "Module comparison", "Report files"],
};

export const researchSpace = {
  nodes: [],
  edges: [],
};

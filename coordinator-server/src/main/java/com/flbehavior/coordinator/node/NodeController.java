package com.flbehavior.coordinator.node;

import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/v1/nodes")
public class NodeController {

    private final NodeService nodeService;

    public NodeController(NodeService nodeService) {
        this.nodeService = nodeService;
    }

    @PostMapping("/register")
    @ResponseStatus(HttpStatus.CREATED)
    public NodeResponse register(@Valid @RequestBody RegisterNodeRequest request) {
        return nodeService.registerNode(request);
    }

    @GetMapping
    public List<NodeResponse> getAllNodes() {
        return nodeService.listNodes();
    }
}

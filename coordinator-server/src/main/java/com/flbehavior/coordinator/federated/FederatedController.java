package com.flbehavior.coordinator.federated;

import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;

@RestController
@RequestMapping("/api/v1/fl")
public class FederatedController {

    private final FederatedService federatedService;

    public FederatedController(FederatedService federatedService) {
        this.federatedService = federatedService;
    }

    @PostMapping("/updates")
    @ResponseStatus(HttpStatus.CREATED)
    public UpdateReceiptResponse submitUpdate(
            @RequestHeader("X-Node-Token") String nodeToken,
            @Valid @RequestBody SubmitUpdateRequest request
    ) {
        return federatedService.submitUpdate(nodeToken, request);
    }

    @GetMapping("/global/latest")
    public ResponseEntity<GlobalModelResponse> getLatestGlobalModel() {
        return federatedService.getLatestGlobalModel()
                .map(ResponseEntity::ok)
                .orElseGet(() -> ResponseEntity.noContent().build());
    }

    @GetMapping("/rounds")
    public List<GlobalModelResponse> listRounds() {
        return federatedService.listRoundsMetadata();
    }
}
